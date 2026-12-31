"""Stage 4 offline mocked unit tests for ControlBot, UserListener, and Alerts."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.broker.client import FlattradeClient
from app.config import load_config
from app.db import Database, utc_now_iso
from app.engine.capital_guard import CapitalGuard
from app.engine.executor import OrderExecutor
from app.engine.position_manager import PositionManager
from app.engine.reconciliation import ReconciliationEngine
from app.engine.trailing_sl import TrailingSLManager
from app.monitoring.alerts import TelegramAlerter
from app.monitoring.health import HealthMonitor
from app.risk.circuit_breaker import CircuitBreaker
from app.risk.risk_manager import RiskManager
from app.telegram.control_bot import ControlBot
from app.telegram.user_listener import UserListener


class Stage4MockApi:
    """In-memory mock of FlattradeApiHelper for Stage 4 tests."""

    def __init__(self) -> None:
        self.order_book: list[dict[str, Any]] = []
        self.positions: list[dict[str, Any]] = []
        self.order_history: dict[str, list[dict[str, Any]]] = {}
        self.placed_orders: list[dict[str, Any]] = []
        self.modified_orders: list[dict[str, Any]] = []
        self.cancelled_orders: list[str] = []
        self.modify_should_fail: bool = False
        self.searchscrip_resp: dict[str, Any] = {
            "stat": "Ok",
            "values": [
                {
                    "exch": "NFO",
                    "token": "55123",
                    "tsym": "NIFTY07JAN27P25600",
                    "ls": "50",
                    "ti": "0.05",
                    "optt": "PE",
                    "strprc": "25600",
                    "exd": "07-JAN-2027",
                }
            ],
        }
        self._seq = 500

    def set_session(self, userid: str, susertoken: str, actid: str | None = None) -> None:
        pass

    def searchscrip(self, exchange: str, searchtext: str) -> dict[str, Any]:
        return self.searchscrip_resp

    def get_quotes(self, exchange: str, token: str) -> dict[str, Any]:
        return {"stat": "Ok", "lp": "102.0"}

    def get_limits(self) -> dict[str, Any]:
        return {"stat": "Ok", "cash": "50000.0"}

    def get_order_book(self) -> list[dict[str, Any]]:
        return list(self.order_book)

    def single_order_history(self, orderno: str) -> list[dict[str, Any]]:
        return list(self.order_history.get(orderno, []))

    def get_positions(self) -> list[dict[str, Any]]:
        return list(self.positions)

    def place_order(self, payload: dict[str, Any]) -> dict[str, Any]:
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


@pytest.mark.asyncio
async def test_control_bot_auth_setgrace_setsl_settarget_and_kill(tmp_path: Path) -> None:
    cfg = load_config(ROOT_DIR / ".env.example", require_secrets=False)
    cfg.paper_trade = False
    cfg.admin_user_id = 777777
    cfg.control_bot_token = "123:abc"

    db = Database(tmp_path / "tradebot.db")
    await db.init()

    try:
        mock_api = Stage4MockApi()
        client = FlattradeClient(cfg, api=mock_api)  # type: ignore[arg-type]
        sent_alerts: list[str] = []
        alerter = TelegramAlerter(
            cfg,
            post_fn=lambda _u, json=None, timeout=10: sent_alerts.append(json["text"]) or _DummyResp(),
        )
        cb = CircuitBreaker(cfg, db, alert_fn=alerter.send_message)
        guard = CapitalGuard(cfg, db)
        executor = OrderExecutor(cfg, db, client, guard)
        pos_mgr = PositionManager(cfg, db, client, executor)
        recon = ReconciliationEngine(cfg, db, client)
        health = HealthMonitor(cfg, db, client, guard, pos_mgr, cb)
        bot = ControlBot(
            config=cfg,
            db=db,
            client=client,
            reconciliation=recon,
            position_manager=pos_mgr,
            circuit_breaker=cb,
            health=health,
            alerter=alerter,
        )

        # 1. Non-admin command MUST be silently ignored
        assert await bot.handle_command(111111, "/status") is None
        assert await bot.handle_command(111111, "/kill") is None

        # 2. /setgrace 0 updates memory & system_state
        cfg.grace_points = 5.0
        resp_grace = await bot.handle_command(777777, "/setgrace 0")
        assert resp_grace is not None and "0.00" in resp_grace
        assert cfg.grace_points == 0.0
        assert db.get_system_state("GRACE_POINTS") == "0.00"

        # Seed an open TG_ position + an ALGO_ order/position on broker
        now = utc_now_iso()
        await db.execute_write(
            lambda conn: conn.execute(
                """
                INSERT INTO trades (id, symbol, exchange, index_name, option_type, strike, qty, initial_sl, current_sl, status, remarks, opened_at)
                VALUES (1, 'NIFTY07JAN27P25600', 'NFO', 'NIFTY', 'PE', 25600, 50, 85.0, 85.0, 'OPEN', 'TG_BOT1', ?)
                """,
                (now,),
            )
        )
        await pos_mgr.open_position(
            trade_id=1,
            symbol="NIFTY07JAN27P25600",
            exchange="NFO",
            product="I",
            filled_qty=50,
            avg_entry_price=100.0,
            sl_price=85.0,
        )
        await pos_mgr.set_sl_order("NIFTY07JAN27P25600", "SL-TG-1", 85.0)
        health.ltp_by_symbol["NIFTY07JAN27P25600"] = 105.0

        # 3. /setsl modifies broker first; if broker rejects, DB is NOT updated
        mock_api.modify_should_fail = True
        rej_sl = await bot.handle_command(777777, "/setsl 92")
        assert rej_sl is not None and "rejected" in rej_sl.lower()
        assert pos_mgr.get_position("NIFTY07JAN27P25600").sl_price == 85.0  # type: ignore[union-attr]

        mock_api.modify_should_fail = False
        ok_sl = await bot.handle_command(777777, "/setsl 92")
        assert ok_sl is not None and "92.00" in ok_sl
        assert mock_api.modified_orders[-1]["trgprc"] == "92.00"
        assert pos_mgr.get_position("NIFTY07JAN27P25600").sl_price == 92.0  # type: ignore[union-attr]

        # 4. /settarget updates target in memory & DB
        ok_tgt = await bot.handle_command(777777, "/settarget 135")
        assert ok_tgt is not None and "135.00" in ok_tgt
        assert pos_mgr.get_position("NIFTY07JAN27P25600").target_price == 135.0  # type: ignore[union-attr]

        # 5. /kill cancels TG_ pending entry, exits TG_ position, ignores ALGO_
        mock_api.order_book = [
            {
                "norenordno": "TG-PEND-BUY",
                "tsym": "NIFTY07JAN27C26000",
                "trantype": "B",
                "status": "OPEN",
                "remarks": "TG_BOT1",
            },
            {
                "norenordno": "SL-TG-1",
                "tsym": "NIFTY07JAN27P25600",
                "trantype": "S",
                "prctyp": "SL-LMT",
                "status": "TRIGGER_PENDING",
                "remarks": "TG_BOT1",
            },
            {
                "norenordno": "ALGO-BUY-999",
                "tsym": "INFY-EQ",
                "trantype": "B",
                "status": "OPEN",
                "remarks": "ALGO_SWING",
            },
        ]
        mock_api.positions = [
            {"tsym": "NIFTY07JAN27P25600", "netqty": "50"},
            {"tsym": "INFY-EQ", "netqty": "10"},
        ]

        kill_resp = await bot.handle_command(777777, "/kill")
        assert kill_resp is not None
        assert "Remaining TG_ exposure: `NONE`" in kill_resp
        assert "TG-PEND-BUY" in mock_api.cancelled_orders
        assert "SL-TG-1" in mock_api.cancelled_orders
        assert "ALGO-BUY-999" not in mock_api.cancelled_orders
        assert db.get_system_state("TRADING_ENABLED") == "false"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_user_listener_no_replay_edit_dedup_and_reply_exit(tmp_path: Path) -> None:
    cfg = load_config(ROOT_DIR / ".env.example", require_secrets=False)
    cfg.paper_trade = True
    cfg.admin_user_id = 777777

    db = Database(tmp_path / "tradebot.db")
    await db.init()

    try:
        mock_api = Stage4MockApi()
        client = FlattradeClient(cfg, api=mock_api)  # type: ignore[arg-type]
        alerter = TelegramAlerter(cfg, post_fn=lambda *_a, **_kw: _DummyResp())
        cb = CircuitBreaker(cfg, db)
        guard = CapitalGuard(cfg, db)
        executor = OrderExecutor(cfg, db, client, guard)
        pos_mgr = PositionManager(cfg, db, client, executor)
        trailing = TrailingSLManager(cfg, client, executor, pos_mgr, cb)
        health = HealthMonitor(cfg, db, client, guard, pos_mgr, cb)
        risk_mgr = RiskManager(cfg, db, cb, client)

        # Use a fixed trading-hours UTC timestamp (10:30 IST on 2026-12-31 Thu)
        startup_ts = datetime(2026, 12, 31, 5, 0, tzinfo=timezone.utc)
        listener = UserListener(
            config=cfg,
            db=db,
            client=client,
            risk_manager=risk_mgr,
            capital_guard=guard,
            executor=executor,
            position_manager=pos_mgr,
            trailing_sl=trailing,
            alerter=alerter,
            health=health,
            startup_ts=startup_ts,
        )

        # 1. Offline replay (before startup_ts) must be ignored
        old_res = await listener.handle_message(
            msg_id=10,
            channel_id=-1001,
            text="BUY NIFTY PE 25600\n100 - 105\nSL: 85",
            msg_ts=startup_ts - timedelta(minutes=5),
        )
        assert old_res == "IGNORED_OFFLINE_REPLAY"

        # 2. Valid live BUY fills & opens position
        live_ts = startup_ts + timedelta(seconds=2)
        buy_res = await listener.handle_message(
            msg_id=11,
            channel_id=-1001,
            text="BUY NIFTY PE 25600\nEntry Range: 100 - 105\nStop Loss: 85\nTarget: 130",
            msg_ts=live_ts,
        )
        assert buy_res == "FILLED:NIFTY07JAN27P25600"
        assert len(pos_mgr.list_open_positions()) == 1

        # 3. MessageEdited on msg_id=11 must NOT duplicate the filled BUY
        edit_res = await listener.handle_message(
            msg_id=11,
            channel_id=-1001,
            text="BUY NIFTY PE 25600\nEntry Range: 100 - 105\nStop Loss: 85",
            msg_ts=live_ts + timedelta(seconds=5),
            is_edited=True,
        )
        assert edit_res == "IGNORED_EDITED_FILLED"
        assert len(pos_mgr.list_open_positions()) == 1

        # 4. Reply-threaded EXIT ("Book profits") closes the open position
        exit_res = await listener.handle_message(
            msg_id=12,
            channel_id=-1001,
            text="Book profits now",
            msg_ts=live_ts + timedelta(seconds=10),
            reply_to_msg_id=11,
        )
        assert exit_res == "EXIT:NIFTY07JAN27P25600"
        assert len(pos_mgr.list_open_positions()) == 0
    finally:
        await db.close()
