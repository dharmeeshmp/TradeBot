"""Stage 3 offline mocked unit tests covering sizing, reservations, execution, SL, and SAFE_MODE."""

from __future__ import annotations

import asyncio
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.broker.api_helper import FlattradeApiError
from app.broker.client import FlattradeClient
from app.config import calculate_lot_size, load_config
from app.db import Database, utc_now_iso
from app.engine.capital_guard import CapitalGuard
from app.engine.executor import OrderExecutor
from app.engine.position_manager import PositionManager
from app.engine.trailing_sl import TrailingSLManager
from app.parser.signal_parser import ProductType, parse_signal
from app.risk.circuit_breaker import CircuitBreaker
from app.risk.risk_manager import RiskManager

IST = timezone(timedelta(hours=5, minutes=30))


class Stage3MockApi:
    """In-memory mock of FlattradeApiHelper for Stage 3 tests."""

    def __init__(self) -> None:
        self.order_book: list[dict[str, Any]] = []
        self.order_history: dict[str, list[dict[str, Any]]] = {}
        self.placed_orders: list[dict[str, Any]] = []
        self.modified_orders: list[dict[str, Any]] = []
        self.cancelled_orders: list[str] = []
        self.place_side_effect: Any = None
        self._seq = 100

    def set_session(self, userid: str, susertoken: str, actid: str | None = None) -> None:
        pass

    def get_order_book(self) -> list[dict[str, Any]]:
        return list(self.order_book)

    def single_order_history(self, orderno: str) -> list[dict[str, Any]]:
        return list(self.order_history.get(orderno, []))

    def get_positions(self) -> list[dict[str, Any]]:
        return []

    def place_order(self, payload: dict[str, Any]) -> dict[str, Any]:
        if callable(self.place_side_effect):
            return self.place_side_effect(payload)
        self._seq += 1
        oid = f"ORD-{self._seq}"
        self.placed_orders.append({"norenordno": oid, **payload})
        return {"stat": "Ok", "norenordno": oid}

    def modify_order(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.modified_orders.append(payload)
        return {"stat": "Ok", "result": payload["norenordno"]}

    def cancel_order(self, orderno: str) -> dict[str, Any]:
        self.cancelled_orders.append(orderno)
        return {"stat": "Ok", "result": orderno}


async def _seed_trade(db: Database, symbol: str = "NIFTY07JAN27P25600", qty: int = 65) -> int:
    now = utc_now_iso()

    def _tx(conn: Any) -> int:
        cur = conn.execute(
            """
            INSERT INTO trades (
                symbol, exchange, index_name, option_type, strike, qty,
                initial_sl, current_sl, status, remarks, opened_at
            ) VALUES (?, 'NFO', 'NIFTY', 'PE', 25600, ?, 85.0, 85.0, 'PENDING', 'TG_BOT1', ?)
            """,
            (symbol, qty, now),
        )
        return int(cur.lastrowid)

    return await db.execute_write(_tx)


# ---------------------------------------------------------------------------
# 1. Risk-based lot sizing
# ---------------------------------------------------------------------------

def test_risk_based_lot_sizing_stage3() -> None:
    # risk=2000, entry=100, sl=85, slippage=2, lot=65 -> (15+2)*65 = 1105 -> floor(2000/1105) = 1 lot
    res1 = calculate_lot_size(
        max_risk_per_trade=2000.0,
        available_capital=50000.0,
        max_lots_per_trade=5,
        entry_high=100.0,
        channel_sl=85.0,
        entry_slippage_buffer=2.0,
        lot_size=65,
    )
    assert res1.lots == 1
    assert res1.qty == 65

    # risk=500 -> floor(500/1105) = 0 lots (skipped, never tightens SL)
    res0 = calculate_lot_size(
        max_risk_per_trade=500.0,
        available_capital=50000.0,
        max_lots_per_trade=5,
        entry_high=100.0,
        channel_sl=85.0,
        entry_slippage_buffer=2.0,
        lot_size=65,
    )
    assert res0.lots == 0


# ---------------------------------------------------------------------------
# 2. Atomic capital_reservations blocking concurrent signals
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_atomic_capital_reservations_blocks_concurrent_overflow(tmp_path: Path) -> None:
    cfg = load_config(ROOT_DIR / ".env.example", require_secrets=False)
    cfg.total_capital = 5000.0
    cfg.max_capital_per_trade = 5000.0
    cfg.max_risk_per_trade = 5000.0
    cfg.max_lots_per_trade = 1
    cfg.entry_slippage_buffer = 0.0

    db = Database(tmp_path / "tradebot.db")
    await db.init()
    guard = CapitalGuard(cfg, db)

    try:
        # Each signal needs 100 * 40 = 4000 on a 5000 bot cap
        r1, r2 = await asyncio.gather(
            guard.size_and_reserve(
                symbol="NIFTY07JAN27P25600",
                entry_low=95.0,
                entry_high=100.0,
                channel_sl=80.0,
                ltp=98.0,
                lot_size=40,
                tick_size=0.05,
                broker_free_cash=50000.0,
            ),
            guard.size_and_reserve(
                symbol="NIFTY07JAN27C26000",
                entry_low=95.0,
                entry_high=100.0,
                channel_sl=80.0,
                ltp=98.0,
                lot_size=40,
                tick_size=0.05,
                broker_free_cash=50000.0,
            ),
        )
        approved_count = sum(1 for r in (r1, r2) if r.approved)
        rejected_count = sum(1 for r in (r1, r2) if not r.approved)
        assert approved_count == 1
        assert rejected_count == 1
        assert guard.get_total_reserved() == 4000.0
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 3. Order timeout -> UNKNOWN -> order book check (no duplicate retry)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_order_timeout_unknown_checks_order_book_without_retry(tmp_path: Path) -> None:
    cfg = load_config(ROOT_DIR / ".env.example", require_secrets=False)
    cfg.paper_trade = False
    db = Database(tmp_path / "tradebot.db")
    await db.init()

    try:
        trade_id = await _seed_trade(db)
        mock_api = Stage3MockApi()
        calls = {"place": 0}

        def _timeout_place(_payload: dict[str, Any]) -> dict[str, Any]:
            calls["place"] += 1
            raise FlattradeApiError("Read timed out")

        mock_api.place_side_effect = _timeout_place
        # Broker actually received and filled the order!
        mock_api.order_book = [
            {
                "norenordno": "ORD-TIMEOUT-1",
                "tsym": "NIFTY07JAN27P25600",
                "trantype": "B",
                "qty": "65",
                "fillshares": "65",
                "avgprc": "99.50",
                "status": "COMPLETE",
                "remarks": "TG_BOT1",
            }
        ]

        client = FlattradeClient(cfg, api=mock_api)  # type: ignore[arg-type]
        executor = OrderExecutor(cfg, db, client)

        res = await executor.place_order_checked(
            trade_id=trade_id,
            exchange="NFO",
            tsym="NIFTY07JAN27P25600",
            qty=65,
            side="BUY",
            order_type="LMT",
            product=ProductType.INTRADAY,
            price=100.0,
        )

        assert calls["place"] == 1  # Never retried blindly!
        assert res.status == "FILLED"
        assert res.broker_order_id == "ORD-TIMEOUT-1"
        assert res.filled_qty == 65
        assert res.avg_fill_price == 99.50
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 4. Partial fill -> SL-LMT sized to actual filled_qty
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_partial_fill_sizes_sl_lmt_to_filled_qty(tmp_path: Path) -> None:
    cfg = load_config(ROOT_DIR / ".env.example", require_secrets=False)
    cfg.paper_trade = False
    db = Database(tmp_path / "tradebot.db")
    await db.init()

    try:
        trade_id = await _seed_trade(db, qty=130)
        mock_api = Stage3MockApi()
        # Entry order fills only 65 out of 130 before timeout & cancel
        mock_api.order_history["ORD-101"] = [
            {
                "norenordno": "ORD-101",
                "status": "CANCELED",
                "fillshares": "65",
                "avgprc": "100.0",
            }
        ]

        client = FlattradeClient(cfg, api=mock_api)  # type: ignore[arg-type]
        guard = CapitalGuard(cfg, db)
        executor = OrderExecutor(cfg, db, client, guard)
        pos_mgr = PositionManager(cfg, db, client, executor)
        cb = CircuitBreaker(cfg, db)
        trailing = TrailingSLManager(cfg, client, executor, pos_mgr, cb)

        entry_res = await executor.submit_and_monitor_entry(
            trade_id=trade_id,
            exchange="NFO",
            tsym="NIFTY07JAN27P25600",
            qty=130,
            price=100.0,
            product=ProductType.INTRADAY,
            poll_interval_sec=0.01,
            timeout_sec=0.02,
        )
        assert entry_res.status == "PARTIALLY_FILLED"
        assert entry_res.filled_qty == 65

        await pos_mgr.open_position(
            trade_id=trade_id,
            symbol="NIFTY07JAN27P25600",
            exchange="NFO",
            product="I",
            filled_qty=entry_res.filled_qty,
            avg_entry_price=entry_res.avg_fill_price,
            sl_price=85.0,
        )
        ok = await trailing.place_initial_sl(symbol="NIFTY07JAN27P25600", ltp=100.0)
        assert ok is True
        sl_order = mock_api.placed_orders[-1]
        assert sl_order["prctyp"] == "SL-LMT"
        assert sl_order["qty"] == "65"  # Sized to actual filled_qty, NOT 130
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 5. SL-LMT escalation after 3s + initial SL-LMT rejection emergency exit
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_sl_lmt_escalation_and_initial_sl_rejection(tmp_path: Path) -> None:
    cfg = load_config(ROOT_DIR / ".env.example", require_secrets=False)
    cfg.paper_trade = False
    cfg.sl_fill_timeout_sec = 3.0
    cfg.sl_escalation_grace = 3.0
    db = Database(tmp_path / "tradebot.db")
    await db.init()

    try:
        t1 = await _seed_trade(db, symbol="NIFTY07JAN27P25600", qty=65)
        mock_api = Stage3MockApi()
        client = FlattradeClient(cfg, api=mock_api)  # type: ignore[arg-type]
        executor = OrderExecutor(cfg, db, client)
        pos_mgr = PositionManager(cfg, db, client, executor)
        cb = CircuitBreaker(cfg, db)
        trailing = TrailingSLManager(cfg, client, executor, pos_mgr, cb)

        await pos_mgr.open_position(
            trade_id=t1,
            symbol="NIFTY07JAN27P25600",
            exchange="NFO",
            product="I",
            filled_qty=65,
            avg_entry_price=100.0,
            sl_price=85.0,
        )
        assert await trailing.place_initial_sl(symbol="NIFTY07JAN27P25600", ltp=100.0) is True
        sl_oid = pos_mgr.get_position("NIFTY07JAN27P25600").sl_order_id  # type: ignore[union-attr]
        assert sl_oid is not None

        # Simulate SL triggered ("OPEN") and unfilled for 3.5s -> escalate to marketable LMT
        mock_api.order_history[sl_oid] = [{"norenordno": sl_oid, "status": "OPEN", "fillshares": "0"}]
        assert await trailing.check_sl_escalation(symbol="NIFTY07JAN27P25600", ltp=84.0, now_mono=100.0) is False
        assert await trailing.check_sl_escalation(symbol="NIFTY07JAN27P25600", ltp=83.5, now_mono=103.5) is True
        assert mock_api.modified_orders[-1]["prctyp"] == "LMT"
        assert mock_api.modified_orders[-1]["prc"] == "80.50"  # 83.5 - 3.0

        # Now test initial SL-LMT rejection -> trips SAFE_MODE & fires immediate LMT exit
        t2 = await _seed_trade(db, symbol="NIFTY07JAN27C26000", qty=65)
        await pos_mgr.open_position(
            trade_id=t2,
            symbol="NIFTY07JAN27C26000",
            exchange="NFO",
            product="I",
            filled_qty=65,
            avg_entry_price=110.0,
            sl_price=95.0,
        )

        def _reject_sl(payload: dict[str, Any]) -> dict[str, Any]:
            if payload["prctyp"] == "SL-LMT":
                return {"stat": "Not_Ok", "emsg": "SL-LMT trigger out of range"}
            mock_api.placed_orders.append({"norenordno": "EMERG-EXIT-1", **payload})
            return {"stat": "Ok", "norenordno": "EMERG-EXIT-1"}

        mock_api.place_side_effect = _reject_sl
        mock_api.order_history["EMERG-EXIT-1"] = [
            {"norenordno": "EMERG-EXIT-1", "status": "COMPLETE", "fillshares": "65", "avgprc": "107.0"}
        ]

        ok2 = await trailing.place_initial_sl(symbol="NIFTY07JAN27C26000", ltp=110.0)
        assert ok2 is False
        assert cb.is_safe_mode() is True
        assert mock_api.placed_orders[-1]["prctyp"] == "LMT"
        assert mock_api.placed_orders[-1]["trantype"] == "S"
        assert pos_mgr.get_position("NIFTY07JAN27C26000").status == "CLOSED"  # type: ignore[union-attr]
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 6. Double-exit lock: cancels SL-LMT and sells only remaining_qty
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_double_exit_lock_cancels_sl_and_sells_remaining_qty(tmp_path: Path) -> None:
    cfg = load_config(ROOT_DIR / ".env.example", require_secrets=False)
    cfg.paper_trade = False
    db = Database(tmp_path / "tradebot.db")
    await db.init()

    try:
        trade_id = await _seed_trade(db, qty=130)
        mock_api = Stage3MockApi()
        # Suppose 65 of 130 already filled on SL-LMT right as cancel was sent!
        mock_api.order_history["SL-1"] = [
            {"norenordno": "SL-1", "status": "CANCELED", "fillshares": "65", "avgprc": "85.0"}
        ]
        mock_api.order_history["ORD-101"] = [
            {"norenordno": "ORD-101", "status": "COMPLETE", "fillshares": "65", "avgprc": "88.0"}
        ]

        client = FlattradeClient(cfg, api=mock_api)  # type: ignore[arg-type]
        executor = OrderExecutor(cfg, db, client)
        pos_mgr = PositionManager(cfg, db, client, executor)

        await pos_mgr.open_position(
            trade_id=trade_id,
            symbol="NIFTY07JAN27P25600",
            exchange="NFO",
            product="I",
            filled_qty=130,
            avg_entry_price=100.0,
            sl_price=85.0,
        )
        await pos_mgr.set_sl_order("NIFTY07JAN27P25600", "SL-1")

        # Fire two concurrent exits -> only 1 executes, cancelling SL-1 and selling 65 remaining
        ex1, ex2 = await asyncio.gather(
            pos_mgr.exit_position(symbol="NIFTY07JAN27P25600", exit_limit_price=88.0, reason="CHANNEL_EXIT"),
            pos_mgr.exit_position(symbol="NIFTY07JAN27P25600", exit_limit_price=88.0, reason="TRAILING_EXIT"),
        )
        assert sum(1 for e in (ex1, ex2) if e.executed) == 1
        assert "SL-1" in mock_api.cancelled_orders
        assert len(mock_api.placed_orders) == 1
        assert mock_api.placed_orders[0]["qty"] == "65"  # 130 - 65 filled on SL
        assert pos_mgr.get_position("NIFTY07JAN27P25600").status == "CLOSED"  # type: ignore[union-attr]
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 7. SAFE_MODE persists across simulated restart & RiskManager blocks entries
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_safe_mode_persists_across_restart_and_blocks_risk_manager(tmp_path: Path) -> None:
    cfg = load_config(ROOT_DIR / ".env.example", require_secrets=False)
    db_path = tmp_path / "tradebot.db"

    # Session 1: trip SAFE_MODE
    db1 = Database(db_path)
    await db1.init()
    cb1 = CircuitBreaker(cfg, db1)
    await cb1.trip("Daily loss limit reached")
    assert cb1.is_safe_mode() is True
    await db1.close()

    # Session 2 (simulated systemd restart): SAFE_MODE must still be active
    db2 = Database(db_path)
    await db2.init()
    try:
        cb2 = CircuitBreaker(cfg, db2)
        assert cb2.is_safe_mode() is True

        rm = RiskManager(cfg, db2, cb2)
        sig = parse_signal("BUY NIFTY PE 25600\n100 - 105\nSL: 85")
        decision = await rm.approve_entry(
            signal=sig,
            symbol="NIFTY07JAN27P25600",
            msg_id=101,
            channel_id=-1001,
            raw_text="BUY NIFTY PE 25600",
            signal_ts=datetime.now(timezone.utc),
            now_utc=datetime(2026, 12, 31, 5, 0, tzinfo=timezone.utc),  # 10:30 IST
            require_fresh_ws=False,
        )
        assert decision.approved is False
        assert "SAFE_MODE" in decision.reason

        # Cannot clear without reconciliation_ok=True
        ok_bad, _ = await cb2.authorize_recovery(reconciliation_ok=False)
        assert ok_bad is False
        assert cb2.is_safe_mode() is True

        ok_good, _ = await cb2.authorize_recovery(reconciliation_ok=True)
        assert ok_good is True
        assert cb2.is_safe_mode() is False
    finally:
        await db2.close()
