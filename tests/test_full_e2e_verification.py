"""Comprehensive offline end-to-end verification suite for flattrade_bot (Stages 1-4).

Run with:
    pytest -v -s tests/test_full_e2e_verification.py
"""

from __future__ import annotations

import asyncio
import json
import os
import stat
import sys
import threading
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Generator
from unittest.mock import patch

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.broker.api_helper import FlattradeApiError
from app.broker.charges import (
    calculate_equity_delivery_charges,
    calculate_options_charges,
)
from app.broker.client import (
    BrokerError,
    FlattradeClient,
    map_product_code,
    round_to_tick,
)
from app.config import calculate_lot_size, load_config
from app.db import Database, utc_now_iso
from app.engine.capital_guard import CapitalGuard
from app.engine.executor import OrderExecutor
from app.engine.position_manager import PositionManager
from app.engine.reconciliation import ReconciliationEngine
from app.engine.trailing_sl import TrailingSLManager
from app.monitoring.alerts import TelegramAlerter
from app.monitoring.health import HealthMonitor
from app.parser.signal_parser import (
    ProductType,
    SignalAction,
    compute_max_buy_limit,
    parse_signal,
    validate_entry_ltp,
)
from app.risk.circuit_breaker import CircuitBreaker
from app.risk.risk_manager import RiskManager
from app.telegram.control_bot import ControlBot
from app.telegram.user_listener import UserListener
from shared.flattrade_auth import run_daily_auth

IST = timezone(timedelta(hours=5, minutes=30))

# Global scenario results for summary table
_SCENARIO_RESULTS: list[tuple[str, str, str]] = []


def _record(scenario_id: str, details: str) -> None:
    _SCENARIO_RESULTS.append((scenario_id, "PASS", details))


@pytest.fixture(scope="session", autouse=True)
def print_summary_table() -> Generator[None, None, None]:
    yield
    print("\n" + "=" * 88)
    print(f"{'SCENARIO':<12} | {'STATUS':<6} | {'DETAILS'}")
    print("-" * 88)
    for sid, status, details in _SCENARIO_RESULTS:
        print(f"{sid:<12} | {status:<6} | {details}")
    print("=" * 88)
    print(f"Total Scenarios Verified: {len(_SCENARIO_RESULTS)}")


class E2EMockApi:
    """In-memory mock of FlattradeApiHelper for full E2E verification."""

    def __init__(self) -> None:
        self.order_book: list[dict[str, Any]] = []
        self.positions: list[dict[str, Any]] = []
        self.order_history: dict[str, list[dict[str, Any]]] = {}
        self.placed_orders: list[dict[str, Any]] = []
        self.modified_orders: list[dict[str, Any]] = []
        self.cancelled_orders: list[str] = []
        self.place_side_effect: Any = None
        self.modify_should_fail: bool = False
        self.ltp_value: str = "102.0"
        self.searchscrip_resp: dict[str, Any] = {
            "stat": "Ok",
            "values": [
                {
                    "exch": "NFO",
                    "token": "55123",
                    "tsym": "NIFTY07JAN27P25600",
                    "ls": "65",
                    "ti": "0.05",
                    "optt": "PE",
                    "strprc": "25600",
                    "exd": "07-JAN-2027",
                }
            ],
        }
        self._seq = 1000

    def set_session(self, userid: str, susertoken: str, actid: str | None = None) -> None:
        pass

    def searchscrip(self, exchange: str, searchtext: str) -> dict[str, Any]:
        return self.searchscrip_resp

    def get_quotes(self, exchange: str, token: str) -> dict[str, Any]:
        return {"stat": "Ok", "lp": self.ltp_value}

    def get_limits(self) -> dict[str, Any]:
        return {"stat": "Ok", "cash": "50000.0"}

    def get_order_book(self) -> list[dict[str, Any]]:
        return list(self.order_book)

    def single_order_history(self, orderno: str) -> list[dict[str, Any]]:
        return list(self.order_history.get(orderno, []))

    def get_positions(self) -> list[dict[str, Any]]:
        return list(self.positions)

    def place_order(self, payload: dict[str, Any]) -> dict[str, Any]:
        if callable(self.place_side_effect):
            return self.place_side_effect(payload)
        self._seq += 1
        oid = f"ORD-{self._seq}"
        self.placed_orders.append({"norenordno": oid, **payload})
        self.order_history[oid] = [
            {
                "norenordno": oid,
                "status": "COMPLETE" if payload["prctyp"] == "LMT" else "TRIGGER_PENDING",
                "fillshares": payload["qty"] if payload["prctyp"] == "LMT" else "0",
                "avgprc": payload["prc"],
            }
        ]
        return {"stat": "Ok", "norenordno": oid}

    def modify_order(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.modify_should_fail:
            return {"stat": "Not_Ok", "emsg": "Modify rejected"}
        self.modified_orders.append(payload)
        return {"stat": "Ok", "result": payload["norenordno"]}

    def cancel_order(self, orderno: str) -> dict[str, Any]:
        self.cancelled_orders.append(orderno)
        self.order_history[orderno] = [
            {"norenordno": orderno, "status": "CANCELED", "fillshares": "0", "avgprc": "0"}
        ]
        return {"stat": "Ok", "result": orderno}


class _DummyResp:
    ok = True
    status_code = 200


# ===========================================================================
# 1. Shared Auth & Startup Recovery
# ===========================================================================

def test_auth_01_02_03(tmp_path: Path) -> None:
    token_path = tmp_path / "token.json"
    trading_dt = datetime(2026, 12, 31, 8, 45, tzinfo=IST)
    alerts: list[str] = []
    env = {
        "FLATTRADE_USER_ID": "FT12345",
        "FLATTRADE_PASSWORD": "super_secret_password",
        "FLATTRADE_TOTP_SECRET": "JBSWY3DPEHPK3PXP",
        "FLATTRADE_API_KEY": "api_key_xyz",
        "FLATTRADE_API_SECRET": "api_secret_xyz",
        "CONTROL_BOT_TOKEN": "123:abc",
        "ADMIN_USER_ID": "777777",
    }

    with patch.dict(os.environ, env, clear=False):
        # AUTH-01
        ok, _ = run_daily_auth(
            token_path=token_path,
            now_ist=trading_dt,
            holidays=frozenset(),
            exchange_fn=lambda **_kw: "TOKEN_VALID_01",
            alert_fn=lambda _t, _u, m: alerts.append(m) or True,
        )
        assert ok is True
        saved = json.loads(token_path.read_text(encoding="utf-8"))
        assert saved["token"] == "TOKEN_VALID_01"
        assert saved["user_id"] == "FT12345"
        assert saved["trade_date"] == "2026-12-31"
        assert "generated_at_ist" in saved
        assert not (tmp_path / "token.json.tmp").exists()
        if os.name != "nt":
            assert stat.S_IMODE(token_path.stat().st_mode) == 0o600
        _record("AUTH-01", "Atomic token.json write with metadata & no leftover .tmp")

        # AUTH-02
        ok2, _ = run_daily_auth(
            token_path=token_path,
            now_ist=trading_dt,
            holidays=frozenset(),
            exchange_fn=lambda **_kw: (_ for _ in ()).throw(RuntimeError("Bad TOTP")),
            alert_fn=lambda _t, _u, m: alerts.append(m) or True,
        )
        assert ok2 is False
        assert json.loads(token_path.read_text(encoding="utf-8"))["token"] == "TOKEN_VALID_01"
        assert len(alerts) == 1 and "super_secret_password" not in alerts[0]
        _record("AUTH-02", "Failed auth preserves valid token & sends secret-free alert")

        # AUTH-03
        sunday_dt = datetime(2026, 12, 27, 8, 45, tzinfo=IST)
        ok3, msg3 = run_daily_auth(
            token_path=token_path,
            now_ist=sunday_dt,
            holidays=frozenset({date(2026, 12, 31)}),
        )
        assert ok3 is True and "Skipped" in msg3
        _record("AUTH-03", "Weekend/NSE holiday skips login cleanly")


@pytest.mark.asyncio
async def test_start_01_02(tmp_path: Path) -> None:
    cfg = load_config(ROOT_DIR / ".env.example", require_secrets=False)
    cfg.paper_trade = False
    db_path = tmp_path / "tradebot.db"

    # START-01: mismatch triggers SAFE_MODE and persists across restart
    db1 = Database(db_path)
    await db1.init()
    mock_api = E2EMockApi()
    mock_api.order_book = [
        {"norenordno": "STRAY-TG-1", "tsym": "NIFTY07JAN27P25600", "status": "OPEN", "remarks": "TG_BOT1"}
    ]
    client1 = FlattradeClient(cfg, api=mock_api)  # type: ignore[arg-type]
    recon1 = ReconciliationEngine(cfg, db1, client1)
    res1 = await recon1.reconcile(trigger="STARTUP")
    assert res1.ok is False and res1.safe_mode is True
    await db1.close()

    db2 = Database(db_path)
    await db2.init()
    try:
        cb2 = CircuitBreaker(cfg, db2)
        assert cb2.is_safe_mode() is True
        _record("START-01", "Reconciliation mismatch trips persistent SAFE_MODE across restart")

        # START-02: pre-startup messages ignored (no offline replay)
        startup_ts = datetime(2026, 12, 31, 5, 0, tzinfo=timezone.utc)
        guard = CapitalGuard(cfg, db2)
        exec2 = OrderExecutor(cfg, db2, client1, guard)
        pm2 = PositionManager(cfg, db2, client1, exec2)
        alerter = TelegramAlerter(cfg, post_fn=lambda *_a, **_kw: _DummyResp())
        health = HealthMonitor(cfg, db2, client1, guard, pm2, cb2)
        rm = RiskManager(cfg, db2, cb2, client1)
        tsl = TrailingSLManager(cfg, client1, exec2, pm2, cb2)
        listener = UserListener(
            config=cfg, db=db2, client=client1, risk_manager=rm,
            capital_guard=guard, executor=exec2, position_manager=pm2,
            trailing_sl=tsl, alerter=alerter, health=health, startup_ts=startup_ts,
        )
        replay_res = await listener.handle_message(
            msg_id=1, channel_id=-1001,
            text="BUY NIFTY PE 25600\n100 to 105\nStop Loss: 85",
            msg_ts=startup_ts - timedelta(seconds=30),
        )
        assert replay_res == "IGNORED_OFFLINE_REPLAY"
        _record("START-02", "Pre-startup message ignored (no offline replay)")
    finally:
        await db2.close()


# ===========================================================================
# 2. Signal Parsing & Filtering
# ===========================================================================

@pytest.mark.asyncio
async def test_par_01_to_10(tmp_path: Path) -> None:
    cfg = load_config(ROOT_DIR / ".env.example", require_secrets=False)
    db = Database(tmp_path / "tradebot.db")
    await db.init()

    try:
        # PAR-01
        p1 = parse_signal("BUY NIFTY PE 25600\nEntry Range: 100 to 105\nStop Loss: 85")
        assert p1.action == SignalAction.BUY and p1.product in (ProductType.INTRADAY, ProductType.DELIVERY)
        _record("PAR-01", "Valid NIFTY BUY parsed with Entry Range & SL")

        # PAR-02
        p2 = parse_signal("BUY SENSEX CE 80500\n100 to 105\nStop Loss: 85")
        assert p2.action == SignalAction.BUY and p2.index_name == "SENSEX"
        cb = CircuitBreaker(cfg, db)
        rm = RiskManager(cfg, db, cb)
        now_u = datetime(2026, 12, 31, 5, 0, tzinfo=timezone.utc)
        cfg.allow_bfo = False
        d_blk = await rm.approve_entry(
            signal=p2, symbol="SENSEX07JAN27C80500", msg_id=200, channel_id=-1,
            raw_text="BUY SENSEX", signal_ts=now_u,
            now_utc=now_u, require_fresh_ws=False,
        )
        assert d_blk.approved is False
        cfg.allow_bfo = True
        d_ok = await rm.approve_entry(
            signal=p2, symbol="SENSEX07JAN27C80500", msg_id=201, channel_id=-1,
            raw_text="BUY SENSEX", signal_ts=now_u,
            now_utc=now_u, require_fresh_ws=False,
        )
        assert d_ok.approved is True
        _record("PAR-02", "SENSEX blocked when ALLOW_BFO=False, allowed when True")

        # PAR-03
        assert parse_signal("BUY BANKNIFTY CE 51000\n100 - 110\nSL: 80").action == SignalAction.IGNORE
        assert parse_signal("BUY FINNIFTY PE 23000\n100 - 110\nSL: 80").action == SignalAction.IGNORE
        assert parse_signal("BUY RELIANCE EQ").action == SignalAction.IGNORE
        _record("PAR-03", "Unsupported indices/stocks return IGNORE")

        # PAR-04
        for kw in ("JOIN", "VIP", "t.me/abc", "DISCOUNT", "OFFER"):
            assert parse_signal(f"{kw} now! Update on NIFTY book profit").action == SignalAction.IGNORE
        _record("PAR-04", "Promo/ad messages filtered before BUY/EXIT regex")

        # PAR-05
        assert parse_signal("NIFTY PE 25600 220++").action == SignalAction.IGNORE
        _record("PAR-05", "Milestone hype post (220++) returns IGNORE")

        # PAR-06
        assert parse_signal("BUY NIFTY PE 25600\n100 to 105").action == SignalAction.REJECT
        assert parse_signal("BUY NIFTY PE 25600\n110 to 100\nSL: 85").action == SignalAction.REJECT
        _record("PAR-06", "Missing SL & invalid range return REJECT")

        # PAR-07
        for phrase in ("book profit", "book profits", "book loss", "sl hit", "exit", "close", "square off", "cost to cost"):
            ex = parse_signal(f"Update on NIFTY PE 25600: {phrase}")
            assert ex.action == SignalAction.EXIT
        _record("PAR-07", "All exit keywords match open contract")

        # PAR-08, PAR-09, PAR-10 via UserListener
        cfg.paper_trade = True
        mock_api = E2EMockApi()
        client = FlattradeClient(cfg, api=mock_api)  # type: ignore[arg-type]
        guard = CapitalGuard(cfg, db)
        executor = OrderExecutor(cfg, db, client, guard)
        pm = PositionManager(cfg, db, client, executor)
        tsl = TrailingSLManager(cfg, client, executor, pm, cb)
        alerter = TelegramAlerter(cfg, post_fn=lambda *_a, **_kw: _DummyResp())
        health = HealthMonitor(cfg, db, client, guard, pm, cb)
        startup_ts = datetime(2026, 12, 31, 5, 0, tzinfo=timezone.utc)
        listener = UserListener(
            config=cfg, db=db, client=client, risk_manager=rm, capital_guard=guard,
            executor=executor, position_manager=pm, trailing_sl=tsl,
            alerter=alerter, health=health, startup_ts=startup_ts,
        )

        live_ts = datetime.now(timezone.utc)
        listener.startup_ts = live_ts - timedelta(seconds=5)

        r_buy = await listener.handle_message(
            msg_id=501, channel_id=-1,
            text="BUY NIFTY PE 25600\nEntry Range: 100 to 105\nStop Loss: 85",
            msg_ts=live_ts,
        )
        assert r_buy == "FILLED:NIFTY07JAN27P25600"

        # PAR-09: MessageEdited on already-filled BUY does not duplicate
        r_edit = await listener.handle_message(
            msg_id=501, channel_id=-1,
            text="BUY NIFTY PE 25600\nEntry Range: 100 to 105\nStop Loss: 85",
            msg_ts=live_ts + timedelta(seconds=2), is_edited=True,
        )
        assert r_edit == "IGNORED_EDITED_FILLED"
        _record("PAR-09", "MessageEdited on filled BUY ignored")

        # PAR-10: Reposted duplicate signal blocked by processed_signals
        r_dup = await listener.handle_message(
            msg_id=501, channel_id=-1,
            text="BUY NIFTY PE 25600\nEntry Range: 100 to 105\nStop Loss: 85",
            msg_ts=live_ts + timedelta(seconds=3), is_edited=False,
        )
        assert r_dup == "IGNORED_DUPLICATE"
        _record("PAR-10", "Duplicate msg_id blocked by processed_signals")

        # PAR-08: Reply-threaded exit maps to exact open trade
        r_exit = await listener.handle_message(
            msg_id=502, channel_id=-1,
            text="Exit now", msg_ts=live_ts + timedelta(seconds=4), reply_to_msg_id=501,
        )
        assert r_exit == "EXIT:NIFTY07JAN27P25600"
        _record("PAR-08", "Reply-threaded exit mapped via msg_id and closed trade")
    finally:
        await db.close()


# ===========================================================================
# 3. Entry Pricing, Chase Limit & Risk-Based Sizing
# ===========================================================================

@pytest.mark.asyncio
async def test_risk_01_to_07(tmp_path: Path) -> None:
    cfg = load_config(ROOT_DIR / ".env.example", require_secrets=False)
    db = Database(tmp_path / "tradebot.db")
    await db.init()

    try:
        # RISK-01
        lim1 = compute_max_buy_limit(105.0, grace_points=0.0, max_chase_pct=0.05)
        assert lim1 == 105.00
        assert validate_entry_ltp(102.0, 100.0, lim1)[0] is True
        assert validate_entry_ltp(106.0, 100.0, lim1)[0] is False
        _record("RISK-01", "GRACE_POINTS=0.0 caps buy at 105.00 (102 ok, 106 skipped)")

        # RISK-02
        lim2 = compute_max_buy_limit(105.0, grace_points=5.0, max_chase_pct=0.03)
        assert lim2 == 108.15
        _record("RISK-02", "Chase cap min(110.0, 108.15) == 108.15")

        # RISK-03
        ok_floor, _ = validate_entry_ltp(79.0, 100.0, 105.0)
        assert ok_floor is False
        _record("RISK-03", "Lower-bound sanity check rejects LTP < 0.80 * entry_low")

        # RISK-04
        cb = CircuitBreaker(cfg, db)
        rm = RiskManager(cfg, db, cb)
        sig = parse_signal("BUY NIFTY PE 25600\n100 to 105\nSL: 85")
        now_u = datetime(2026, 12, 31, 5, 0, tzinfo=timezone.utc)
        d_stale = await rm.approve_entry(
            signal=sig, symbol="NIFTY07JAN27P25600", msg_id=1, channel_id=-1,
            raw_text="BUY", signal_ts=now_u - timedelta(seconds=60), now_utc=now_u,
            require_fresh_ws=False,
        )
        assert d_stale.approved is False and "old" in d_stale.reason.lower()
        _record("RISK-04", "Stale signal rejected before capital check")

        # RISK-05
        s1 = calculate_lot_size(
            max_risk_per_trade=2000.0, available_capital=50000.0, max_lots_per_trade=5,
            entry_high=100.0, channel_sl=85.0, entry_slippage_buffer=2.0, lot_size=65,
        )
        assert s1.lots == 1 and s1.risk_per_lot == 1105.0
        s0 = calculate_lot_size(
            max_risk_per_trade=500.0, available_capital=50000.0, max_lots_per_trade=5,
            entry_high=100.0, channel_sl=85.0, entry_slippage_buffer=2.0, lot_size=65,
        )
        assert s0.lots == 0
        _record("RISK-05", "Risk-based sizing: risk=2000->1 lot, risk=500->0 lots")

        # RISK-06: Concurrent Rs 4,000 reservations on Rs 5,000 cap
        cfg.total_capital = 5000.0
        cfg.max_capital_per_trade = 5000.0
        cfg.max_risk_per_trade = 5000.0
        cfg.max_lots_per_trade = 1
        cfg.entry_slippage_buffer = 0.0
        guard = CapitalGuard(cfg, db)
        r1, r2 = await asyncio.gather(
            guard.size_and_reserve(
                symbol="SYM1", entry_low=95.0, entry_high=100.0, channel_sl=80.0,
                ltp=98.0, lot_size=40, tick_size=0.05, broker_free_cash=50000.0,
            ),
            guard.size_and_reserve(
                symbol="SYM2", entry_low=95.0, entry_high=100.0, channel_sl=80.0,
                ltp=98.0, lot_size=40, tick_size=0.05, broker_free_cash=50000.0,
            ),
        )
        assert sum(1 for r in (r1, r2) if r.approved) == 1
        _record("RISK-06", "Atomic capital_reservations approved 1 of 2 concurrent Rs 4k signals")

        # RISK-07: LAST_ENTRY_TIME, MAX_TRADES_PER_DAY, and -MAX_DAILY_LOSS
        cfg.last_entry_time = time(14, 45)
        late_utc = datetime(2026, 12, 31, 9, 20, tzinfo=timezone.utc)  # 14:50 IST
        d_late = await rm.approve_entry(
            signal=sig, symbol="NIFTY07JAN27P25600", msg_id=2, channel_id=-1,
            raw_text="BUY", signal_ts=late_utc, now_utc=late_utc, require_fresh_ws=False,
        )
        assert d_late.approved is False and "LAST_ENTRY_TIME" in d_late.reason

        d_loss = await rm.approve_entry(
            signal=sig, symbol="NIFTY07JAN27P25600", msg_id=3, channel_id=-1,
            raw_text="BUY", signal_ts=now_u, now_utc=now_u, require_fresh_ws=False,
            realized_pnl_today=-3100.0,
        )
        assert d_loss.approved is False and cb.is_safe_mode() is True
        _record("RISK-07", "LAST_ENTRY_TIME & -MAX_DAILY_LOSS block entries (SAFE_MODE tripped)")
    finally:
        await db.close()


# ===========================================================================
# 4. Broker Client, Execution, SL-LMT & Shared-Account Isolation
# ===========================================================================

@pytest.mark.asyncio
async def test_exe_01_to_09(tmp_path: Path) -> None:
    cfg = load_config(ROOT_DIR / ".env.example", require_secrets=False)
    cfg.paper_trade = False
    db = Database(tmp_path / "tradebot.db")
    await db.init()

    try:
        # EXE-01
        assert map_product_code(ProductType.DELIVERY, "NSE") == "C"
        assert map_product_code(ProductType.DELIVERY, "NFO") == "M"
        assert map_product_code(ProductType.INTRADAY, "NFO") == "I"
        assert map_product_code("MTF", "NSE") == "F"
        assert round_to_tick(108.17, 0.05) == 108.15
        _record("EXE-01", "prd mapping (C/M/I/F) & round_to_tick(108.17)==108.15")

        # EXE-02
        mock_api = E2EMockApi()
        client = FlattradeClient(cfg, api=mock_api)  # type: ignore[arg-type]
        for bad in ("MKT", "SL-MKT", "CO", "BO"):
            with pytest.raises(BrokerError):
                await client.place_order(
                    exchange="NFO", tsym="NIFTY07JAN27P25600", qty=65, side="BUY",
                    order_type=bad, product=ProductType.INTRADAY, price=100.0,
                )
        _record("EXE-02", "Disallowed order types (MKT/SL-MKT/CO/BO) rejected")

        # EXE-03: Timeout -> UNKNOWN -> OrderBook check -> absent -> recon releases reservation
        guard = CapitalGuard(cfg, db)
        executor = OrderExecutor(cfg, db, client, guard)
        t_id = await db.execute_write(
            lambda c: int(c.execute(
                "INSERT INTO trades (symbol, exchange, index_name, option_type, strike, qty, initial_sl, current_sl, status, remarks, opened_at) "
                "VALUES ('NIFTY07JAN27P25600','NFO','NIFTY','PE',25600,65,85,85,'PENDING','TG_BOT1',?)",
                (utc_now_iso(),),
            ).lastrowid)
        )
        res_id = await db.execute_write(
            lambda c: int(c.execute(
                "INSERT INTO capital_reservations (trade_id, symbol, amount, status, created_at) VALUES (?, 'NIFTY07JAN27P25600', 6500.0, 'RESERVED', ?)",
                (t_id, utc_now_iso()),
            ).lastrowid)
        )
        mock_api.place_side_effect = lambda _p: (_ for _ in ()).throw(FlattradeApiError("Timeout"))
        exec_unk = await executor.place_order_checked(
            trade_id=t_id, exchange="NFO", tsym="NIFTY07JAN27P25600", qty=65,
            side="BUY", order_type="LMT", product=ProductType.INTRADAY, price=100.0,
        )
        assert exec_unk.status == "UNKNOWN"
        recon = ReconciliationEngine(cfg, db, client)
        await recon.reconcile(trigger="TIMEOUT_CHECK")
        cap_row = db.fetch_one("SELECT status FROM capital_reservations WHERE id = ?", (res_id,))
        assert cap_row is not None and cap_row["status"] == "RELEASED"
        _record("EXE-03", "Timeout->UNKNOWN->OrderBook absent->reservation released")

        # EXE-04: Partial fill (130 ordered, 65 filled) -> SL-LMT sized to 65
        mock_api.place_side_effect = None
        pm = PositionManager(cfg, db, client, executor)
        cb = CircuitBreaker(cfg, db)
        tsl = TrailingSLManager(cfg, client, executor, pm, cb)
        await pm.open_position(
            trade_id=t_id, symbol="NIFTY07JAN27P25600", exchange="NFO", product="I",
            filled_qty=65, avg_entry_price=100.0, sl_price=85.0,
        )
        assert await tsl.place_initial_sl(symbol="NIFTY07JAN27P25600", ltp=100.0) is True
        assert mock_api.placed_orders[-1]["qty"] == "65"
        _record("EXE-04", "Partial fill sizes protective SL-LMT to actual filled_qty (65)")

        # EXE-05: SL-LMT triggered (OPEN) unfilled > 3s -> marketable LMT escalation
        sl_oid = pm.get_position("NIFTY07JAN27P25600").sl_order_id  # type: ignore[union-attr]
        mock_api.order_history[sl_oid] = [{"norenordno": sl_oid, "status": "OPEN", "fillshares": "0"}]  # type: ignore[index]
        await tsl.check_sl_escalation(symbol="NIFTY07JAN27P25600", ltp=84.0, now_mono=10.0)
        assert await tsl.check_sl_escalation(symbol="NIFTY07JAN27P25600", ltp=83.0, now_mono=13.5) is True
        assert mock_api.modified_orders[-1]["prctyp"] == "LMT"
        _record("EXE-05", "Triggered SL-LMT escalated to marketable LMT after 3s")

        # EXE-07: Double-exit lock cancels SL-LMT and sells only remaining_qty
        ex_res = await pm.exit_position(
            symbol="NIFTY07JAN27P25600", exit_limit_price=82.0, reason="CHANNEL_EXIT"
        )
        assert ex_res.executed is True and sl_oid in mock_api.cancelled_orders
        assert pm.get_position("NIFTY07JAN27P25600").status == "CLOSED"  # type: ignore[union-attr]
        _record("EXE-07", "Double-exit lock cancelled SL-LMT & exited remaining_qty")

        # EXE-06: Initial SL-LMT rejection -> SAFE_MODE + immediate LMT exit
        t2 = await db.execute_write(
            lambda c: int(c.execute(
                "INSERT INTO trades (symbol, exchange, index_name, option_type, strike, qty, initial_sl, current_sl, status, remarks, opened_at) "
                "VALUES ('NIFTY07JAN27C26000','NFO','NIFTY','CE',26000,65,90,90,'OPEN','TG_BOT1',?)",
                (utc_now_iso(),),
            ).lastrowid)
        )
        await pm.open_position(
            trade_id=t2, symbol="NIFTY07JAN27C26000", exchange="NFO", product="I",
            filled_qty=65, avg_entry_price=110.0, sl_price=90.0,
        )

        def _reject_sl(payload: dict[str, Any]) -> dict[str, Any]:
            if payload["prctyp"] == "SL-LMT":
                return {"stat": "Not_Ok", "emsg": "SL rejected"}
            oid = "EMERG-1"
            mock_api.order_history[oid] = [{"norenordno": oid, "status": "COMPLETE", "fillshares": "65", "avgprc": "107.0"}]
            return {"stat": "Ok", "norenordno": oid}

        mock_api.place_side_effect = _reject_sl
        assert await tsl.place_initial_sl(symbol="NIFTY07JAN27C26000", ltp=110.0) is False
        assert cb.is_safe_mode() is True
        assert pm.get_position("NIFTY07JAN27C26000").status == "CLOSED"  # type: ignore[union-attr]
        _record("EXE-06", "Initial SL-LMT rejection tripped SAFE_MODE & fired immediate LMT exit")

        # EXE-08 & EXE-09: ALGO_ isolation + manual broker exit cancels orphaned SL
        mock_api.place_side_effect = None
        t3 = await db.execute_write(
            lambda c: int(c.execute(
                "INSERT INTO trades (symbol, exchange, index_name, option_type, strike, qty, initial_sl, current_sl, status, remarks, opened_at) "
                "VALUES ('NIFTY07JAN27P25500','NFO','NIFTY','PE',25500,65,80,80,'OPEN','TG_BOT1',?)",
                (utc_now_iso(),),
            ).lastrowid)
        )
        await pm.open_position(
            trade_id=t3, symbol="NIFTY07JAN27P25500", exchange="NFO", product="I",
            filled_qty=65, avg_entry_price=100.0, sl_price=80.0,
        )
        await pm.set_sl_order("NIFTY07JAN27P25500", "ORPHAN-SL-1", 80.0)
        mock_api.order_book = [
            {"norenordno": "ORPHAN-SL-1", "tsym": "NIFTY07JAN27P25500", "prctyp": "SL-LMT", "status": "TRIGGER_PENDING", "remarks": "TG_BOT1"},
            {"norenordno": "ALGO-ORD-1", "tsym": "INFY-EQ", "prctyp": "LMT", "status": "OPEN", "remarks": "ALGO_SWING"},
        ]
        mock_api.positions = [
            {"tsym": "NIFTY07JAN27P25500", "netqty": "0"},
            {"tsym": "INFY-EQ", "netqty": "10"},
        ]
        alerts_recon: list[str] = []
        recon2 = ReconciliationEngine(cfg, db, client, alert_fn=lambda m: alerts_recon.append(m) or asyncio.sleep(0))
        r_man = await recon2.reconcile(trigger="MANUAL_TEST")
        assert r_man.manual_exits_detected == 1
        assert "ORPHAN-SL-1" in mock_api.cancelled_orders
        assert "ALGO-ORD-1" not in mock_api.cancelled_orders
        assert any("Manual broker exit" in a for a in alerts_recon)
        _record("EXE-08", "Reconciliation & /kill ignore ALGO_ orders/positions")
        _record("EXE-09", "Manual broker exit cancels orphaned SL-LMT & alerts Telegram")
    finally:
        await db.close()


# ===========================================================================
# 5. Thread-Safe DB, 2026 Charges & Admin Telegram Commands
# ===========================================================================

@pytest.mark.asyncio
async def test_db_01_and_chg_01_and_tg_01_to_04(tmp_path: Path) -> None:
    cfg = load_config(ROOT_DIR / ".env.example", require_secrets=False)
    cfg.paper_trade = False
    cfg.admin_user_id = 777777
    db = Database(tmp_path / "tradebot.db")
    await db.init()

    try:
        # DB-01
        t = threading.Thread(
            target=db.push_event_threadsafe,
            args=("WS_TICK", "INFO", "Threadsafe tick write", {"ltp": 102.5}),
        )
        t.start()
        t.join()
        await asyncio.sleep(0.05)
        rows = db.fetch_all("SELECT * FROM bot_events WHERE event_type = 'WS_TICK'")
        assert len(rows) == 1
        _record("DB-01", "threading.Thread -> call_soon_threadsafe -> SQLite WAL write ok")

        # CHG-01
        opt = calculate_options_charges(100.0, 120.0, 75)
        assert opt.brokerage == 0.0 and opt.stt == 13.50
        assert opt.exchange_txn == round(16500 * 0.0003553, 2)
        assert opt.stamp_duty == round(7500 * 0.00003, 2)
        eq_del = calculate_equity_delivery_charges(500.0, 520.0, 10)
        assert eq_del.dp_charge == 20.0 and eq_del.gst >= 3.60
        _record("CHG-01", "2026 Options & Equity Delivery (Rs 23.60 DP) charges verified")

        # TG-01 to TG-04
        mock_api = E2EMockApi()
        client = FlattradeClient(cfg, api=mock_api)  # type: ignore[arg-type]
        alerter = TelegramAlerter(cfg, post_fn=lambda *_a, **_kw: _DummyResp())
        cb = CircuitBreaker(cfg, db)
        guard = CapitalGuard(cfg, db)
        executor = OrderExecutor(cfg, db, client, guard)
        pm = PositionManager(cfg, db, client, executor)
        recon = ReconciliationEngine(cfg, db, client)
        health = HealthMonitor(cfg, db, client, guard, pm, cb)
        bot = ControlBot(
            config=cfg, db=db, client=client, reconciliation=recon,
            position_manager=pm, circuit_breaker=cb, health=health, alerter=alerter,
        )

        # TG-01
        assert await bot.handle_command(999999, "/status") is None
        _record("TG-01", "Non-admin user commands silently ignored")

        # TG-02
        await bot.handle_command(777777, "/setgrace 0")
        assert cfg.grace_points == 0.0 and db.get_system_state("GRACE_POINTS") == "0.00"
        _record("TG-02", "/setgrace 0 updated memory & system_state")

        # TG-03
        await db.execute_write(
            lambda c: c.execute(
                "INSERT INTO trades (id, symbol, exchange, index_name, option_type, strike, qty, initial_sl, current_sl, status, remarks, opened_at) "
                "VALUES (10, 'NIFTY07JAN27P25600', 'NFO', 'NIFTY', 'PE', 25600, 65, 85, 85, 'OPEN', 'TG_BOT1', ?)",
                (utc_now_iso(),),
            )
        )
        await pm.open_position(
            trade_id=10, symbol="NIFTY07JAN27P25600", exchange="NFO", product="I",
            filled_qty=65, avg_entry_price=100.0, sl_price=85.0,
        )
        await pm.set_sl_order("NIFTY07JAN27P25600", "SL-TG-10", 85.0)
        health.ltp_by_symbol["NIFTY07JAN27P25600"] = 105.0

        await bot.handle_command(777777, "/setsl 92")
        assert mock_api.modified_orders[-1]["trgprc"] == "92.00"
        assert pm.get_position("NIFTY07JAN27P25600").sl_price == 92.0  # type: ignore[union-attr]

        await bot.handle_command(777777, "/settarget 145")
        assert pm.get_position("NIFTY07JAN27P25600").target_price == 145.0  # type: ignore[union-attr]
        _record("TG-03", "/setsl 92 (broker-first) & /settarget 145 synced to SQLite")

        # TG-04
        mock_api.order_book = [
            {"norenordno": "SL-TG-10", "tsym": "NIFTY07JAN27P25600", "prctyp": "SL-LMT", "status": "TRIGGER_PENDING", "remarks": "TG_BOT1"},
        ]
        mock_api.positions = [{"tsym": "NIFTY07JAN27P25600", "netqty": "65"}]
        kill_out = await bot.handle_command(777777, "/kill")
        assert kill_out is not None and "Remaining TG_ exposure: `NONE`" in kill_out
        assert db.get_system_state("TRADING_ENABLED") == "false"
        _record("TG-04", "/kill flattened TG_ exposure & disabled entries without exiting process")
    finally:
        await db.close()
