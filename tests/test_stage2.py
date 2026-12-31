"""Stage 2 offline mocked verification tests (zero real network or order calls)."""

from __future__ import annotations

import json
import os
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.broker.client import (
    BrokerError,
    FlattradeClient,
    map_product_code,
    round_to_tick,
)
from app.config import load_config
from app.db import Database, utc_now_iso
from app.engine.reconciliation import ReconciliationEngine
from app.parser.signal_parser import ProductType
from shared.flattrade_auth import run_daily_auth

IST = timezone(timedelta(hours=5, minutes=30))


class MockApiHelper:
    """In-memory mock of FlattradeApiHelper for offline testing."""

    def __init__(self) -> None:
        self.userid = ""
        self.susertoken = ""
        self.order_book: list[dict[str, Any]] = []
        self.positions: list[dict[str, Any]] = []
        self.searchscrip_resp: dict[str, Any] = {"stat": "Ok", "values": []}
        self.cancelled_orders: list[str] = []
        self.placed_orders: list[dict[str, Any]] = []

    def set_session(self, userid: str, susertoken: str, actid: str | None = None) -> None:
        self.userid = userid
        self.susertoken = susertoken

    def searchscrip(self, exchange: str, searchtext: str) -> dict[str, Any]:
        return self.searchscrip_resp

    def get_order_book(self) -> list[dict[str, Any]]:
        return list(self.order_book)

    def get_positions(self) -> list[dict[str, Any]]:
        return list(self.positions)

    def cancel_order(self, orderno: str) -> dict[str, Any]:
        self.cancelled_orders.append(orderno)
        return {"stat": "Ok", "result": orderno}

    def place_order(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.placed_orders.append(payload)
        return {"stat": "Ok", "norenordno": "261231000001"}


# ---------------------------------------------------------------------------
# 1. Atomic token.json tests
# ---------------------------------------------------------------------------

def test_atomic_token_write_and_failure_preservation(tmp_path: Path) -> None:
    token_path = tmp_path / "token.json"
    trading_dt = datetime(2026, 12, 31, 8, 45, tzinfo=IST)  # Thursday
    alerts: list[str] = []

    env = {
        "FLATTRADE_USER_ID": "FT12345",
        "FLATTRADE_PASSWORD": "secret_password",
        "FLATTRADE_TOTP_SECRET": "JBSWY3DPEHPK3PXP",
        "FLATTRADE_API_KEY": "api_key_1",
        "FLATTRADE_API_SECRET": "api_secret_1",
        "CONTROL_BOT_TOKEN": "bot:tok",
        "ADMIN_USER_ID": "99999",
    }

    with patch.dict(os.environ, env, clear=False):
        ok, _ = run_daily_auth(
            token_path=token_path,
            now_ist=trading_dt,
            holidays=frozenset(),
            exchange_fn=lambda **_kw: "VALID_TOKEN_DAY1",
            alert_fn=lambda _t, _u, m: alerts.append(m) or True,
        )
        assert ok is True
        assert token_path.exists()
        saved = json.loads(token_path.read_text(encoding="utf-8"))
        assert saved["token"] == "VALID_TOKEN_DAY1"
        assert saved["user_id"] == "FT12345"
        assert saved["trade_date"] == "2026-12-31"
        assert not (tmp_path / "token.json.tmp").exists()

        # Simulate failed auth on next attempt -> old valid token MUST remain intact
        def _fail_exchange(**_kw: Any) -> str:
            raise RuntimeError("Invalid TOTP")

        ok2, _ = run_daily_auth(
            token_path=token_path,
            now_ist=trading_dt,
            holidays=frozenset(),
            exchange_fn=_fail_exchange,
            alert_fn=lambda _t, _u, m: alerts.append(m) or True,
        )
        assert ok2 is False
        preserved = json.loads(token_path.read_text(encoding="utf-8"))
        assert preserved["token"] == "VALID_TOKEN_DAY1"
        assert len(alerts) == 1
        assert "secret_password" not in alerts[0]

        # Weekend / NSE holiday check skips login cleanly
        sunday_dt = datetime(2026, 12, 27, 8, 45, tzinfo=IST)
        ok3, msg3 = run_daily_auth(
            token_path=token_path,
            now_ist=sunday_dt,
            holidays=frozenset({date(2026, 12, 31)}),
            exchange_fn=_fail_exchange,
        )
        assert ok3 is True
        assert "Skipped" in msg3


# ---------------------------------------------------------------------------
# 2 & 3. Product mapping, tick rounding, searchscrip, & disallowed order types
# ---------------------------------------------------------------------------

def test_product_mapping_and_tick_rounding() -> None:
    assert map_product_code(ProductType.DELIVERY, "NSE") == "C"
    assert map_product_code(ProductType.DELIVERY, "NFO") == "M"
    assert map_product_code(ProductType.INTRADAY, "NFO") == "I"
    assert map_product_code("MTF", "NSE") == "F"

    assert round_to_tick(102.43, 0.05) == 102.45
    assert round_to_tick(102.42, 0.05) == 102.40
    assert round_to_tick(85.00, 0.05) == 85.00


@pytest.mark.asyncio
async def test_client_searchscrip_and_order_constraints(tmp_path: Path) -> None:
    cfg = load_config(ROOT_DIR / ".env.example", require_secrets=False)
    cfg.paper_trade = False
    cfg.allow_bfo = False
    cfg.shared_token_path = tmp_path / "token.json"
    cfg.shared_token_path.write_text(
        json.dumps(
            {
                "user_id": "FT12345",
                "token": "TOK123",
                "trade_date": datetime.now(IST).date().isoformat(),
            }
        ),
        encoding="utf-8",
    )

    mock_api = MockApiHelper()
    mock_api.searchscrip_resp = {
        "stat": "Ok",
        "values": [
            {
                "exch": "NFO",
                "token": "55123",
                "tsym": "NIFTY07JAN27P25600",
                "ls": "75",
                "ti": "0.05",
                "optt": "PE",
                "strprc": "25600",
                "exd": "07-JAN-2027",
            },
            {
                "exch": "NFO",
                "token": "55999",
                "tsym": "NIFTY14JAN27P25600",
                "ls": "75",
                "ti": "0.05",
                "optt": "PE",
                "strprc": "25600",
                "exd": "14-JAN-2027",
            },
        ],
    }

    client = FlattradeClient(cfg, api=mock_api)  # type: ignore[arg-type]
    client.load_shared_token()

    contract = await client.resolve_option_contract("NIFTY", 25600, "PE")
    assert contract.tsym == "NIFTY07JAN27P25600"
    assert contract.lot_size == 75
    assert contract.tick_size == 0.05
    assert contract.exchange == "NFO"

    # ALLOW_BFO=False blocks SENSEX
    with pytest.raises(BrokerError, match="ALLOW_BFO=False"):
        await client.resolve_option_contract("SENSEX", 80500, "CE")

    # Reject disallowed order types (MKT, SL-MKT)
    for bad_type in ("MKT", "SL-MKT", "CO", "BO"):
        with pytest.raises(BrokerError, match="disallowed"):
            await client.place_order(
                exchange="NFO",
                tsym="NIFTY07JAN27P25600",
                qty=75,
                side="BUY",
                order_type=bad_type,
                product=ProductType.INTRADAY,
                price=102.0,
            )

    # Valid LMT order attaches TG_BOT1 remarks and prd="I"
    res = await client.place_order(
        exchange="NFO",
        tsym="NIFTY07JAN27P25600",
        qty=75,
        side="BUY",
        order_type="LMT",
        product=ProductType.INTRADAY,
        price=102.43,
    )
    assert res["stat"] == "Ok"
    assert mock_api.placed_orders[0]["remarks"] == "TG_BOT1"
    assert mock_api.placed_orders[0]["prd"] == "I"
    assert mock_api.placed_orders[0]["prc"] == "102.45"


# ---------------------------------------------------------------------------
# 4, 5, 6. Reconciliation tests: UNKNOWN, orphaned SL, ALGO_ isolation
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_reconciliation_unknown_orders_and_algo_isolation(tmp_path: Path) -> None:
    cfg = load_config(ROOT_DIR / ".env.example", require_secrets=False)
    cfg.paper_trade = False
    db = Database(tmp_path / "tradebot.db")
    await db.init()

    try:
        now = utc_now_iso()

        def _seed(conn: Any) -> None:
            # Trade 1: UNKNOWN order found on broker as COMPLETE
            conn.execute(
                """
                INSERT INTO trades (id, symbol, exchange, index_name, option_type, strike, qty, initial_sl, current_sl, status, remarks, opened_at)
                VALUES (1, 'NIFTY07JAN27P25600', 'NFO', 'NIFTY', 'PE', 25600, 75, 85.0, 85.0, 'OPEN', 'TG_BOT1', ?)
                """,
                (now,),
            )
            conn.execute(
                """
                INSERT INTO positions (symbol, trade_id, exchange, product, qty, entry_price, current_sl, status, remarks, updated_at)
                VALUES ('NIFTY07JAN27P25600', 1, 'NFO', 'I', 75, 102.0, 85.0, 'OPEN', 'TG_BOT1', ?)
                """,
                (now,),
            )
            conn.execute(
                """
                INSERT INTO orders (id, idempotency_key, trade_id, broker_order_id, symbol, exchange, side, order_type, product, qty, price, status, remarks, created_at, updated_at)
                VALUES (10, 'idem-1', 1, 'ORD-FOUND', 'NIFTY07JAN27P25600', 'NFO', 'B', 'LMT', 'I', 75, 102.0, 'UNKNOWN', 'TG_BOT1', ?, ?)
                """,
                (now, now),
            )

            # Trade 2: UNKNOWN order absent on broker -> release reservation
            conn.execute(
                """
                INSERT INTO trades (id, symbol, exchange, index_name, option_type, strike, qty, initial_sl, current_sl, status, remarks, opened_at)
                VALUES (2, 'NIFTY07JAN27C26000', 'NFO', 'NIFTY', 'CE', 26000, 75, 90.0, 90.0, 'PENDING', 'TG_BOT1', ?)
                """,
                (now,),
            )
            conn.execute(
                """
                INSERT INTO orders (id, idempotency_key, trade_id, broker_order_id, symbol, exchange, side, order_type, product, qty, price, status, remarks, created_at, updated_at)
                VALUES (11, 'idem-2', 2, 'ORD-MISSING', 'NIFTY07JAN27C26000', 'NFO', 'B', 'LMT', 'I', 75, 105.0, 'UNKNOWN', 'TG_BOT1', ?, ?)
                """,
                (now, now),
            )
            conn.execute(
                """
                INSERT INTO capital_reservations (trade_id, symbol, amount, status, created_at)
                VALUES (2, 'NIFTY07JAN27C26000', 7875.0, 'RESERVED', ?)
                """,
                (now,),
            )

        await db.execute_write(_seed)

        mock_api = MockApiHelper()
        mock_api.order_book = [
            {
                "norenordno": "ORD-FOUND",
                "tsym": "NIFTY07JAN27P25600",
                "status": "COMPLETE",
                "fillshares": "75",
                "avgprc": "101.50",
                "remarks": "TG_BOT1",
            },
            # Separate algo_engine order must be completely ignored
            {
                "norenordno": "ALGO-999",
                "tsym": "RELIANCE-EQ",
                "status": "OPEN",
                "remarks": "ALGO_SWING",
            },
        ]
        mock_api.positions = [
            {"tsym": "NIFTY07JAN27P25600", "netqty": "75"},
            {"tsym": "RELIANCE-EQ", "netqty": "100"},  # algo_engine position
        ]

        client = FlattradeClient(cfg, api=mock_api)  # type: ignore[arg-type]
        recon = ReconciliationEngine(cfg, db, client)
        res = await recon.reconcile(trigger="STARTUP")

        assert res.ok is True
        assert res.safe_mode is False
        assert res.resolved_unknown_orders == 2

        ord_found = db.fetch_one("SELECT * FROM orders WHERE id = 10")
        assert ord_found is not None
        assert ord_found["status"] == "FILLED"
        assert ord_found["filled_qty"] == 75
        assert ord_found["avg_fill_price"] == 101.50

        ord_missing = db.fetch_one("SELECT * FROM orders WHERE id = 11")
        assert ord_missing is not None
        assert ord_missing["status"] == "FAILED_NOT_SUBMITTED"

        cap_res = db.fetch_one("SELECT * FROM capital_reservations WHERE trade_id = 2")
        assert cap_res is not None
        assert cap_res["status"] == "RELEASED"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_reconciliation_manual_exit_cancels_orphaned_sl(tmp_path: Path) -> None:
    cfg = load_config(ROOT_DIR / ".env.example", require_secrets=False)
    cfg.paper_trade = False
    db = Database(tmp_path / "tradebot.db")
    await db.init()

    alerts: list[str] = []

    async def _alert(msg: str) -> None:
        alerts.append(msg)

    try:
        now = utc_now_iso()

        def _seed(conn: Any) -> None:
            conn.execute(
                """
                INSERT INTO trades (id, symbol, exchange, index_name, option_type, strike, qty, initial_sl, current_sl, status, remarks, opened_at)
                VALUES (1, 'NIFTY07JAN27P25600', 'NFO', 'NIFTY', 'PE', 25600, 75, 85.0, 85.0, 'OPEN', 'TG_BOT1', ?)
                """,
                (now,),
            )
            conn.execute(
                """
                INSERT INTO positions (symbol, trade_id, exchange, product, qty, entry_price, current_sl, sl_order_id, status, remarks, updated_at)
                VALUES ('NIFTY07JAN27P25600', 1, 'NFO', 'I', 75, 102.0, 85.0, 'SL-ORD-1', 'OPEN', 'TG_BOT1', ?)
                """,
                (now,),
            )
            conn.execute(
                """
                INSERT INTO orders (id, idempotency_key, trade_id, broker_order_id, symbol, exchange, side, order_type, product, qty, price, trigger_price, status, remarks, created_at, updated_at)
                VALUES (20, 'idem-sl-1', 1, 'SL-ORD-1', 'NIFTY07JAN27P25600', 'NFO', 'S', 'SL-LMT', 'I', 75, 83.0, 85.0, 'TRIGGER_PENDING', 'TG_BOT1', ?, ?)
                """,
                (now, now),
            )

        await db.execute_write(_seed)

        mock_api = MockApiHelper()
        mock_api.order_book = [
            {
                "norenordno": "SL-ORD-1",
                "tsym": "NIFTY07JAN27P25600",
                "prctyp": "SL-LMT",
                "status": "TRIGGER_PENDING",
                "remarks": "TG_BOT1",
            }
        ]
        # Broker shows netqty == 0 (user closed manually in Flattrade app)
        mock_api.positions = [{"tsym": "NIFTY07JAN27P25600", "netqty": "0"}]

        client = FlattradeClient(cfg, api=mock_api)  # type: ignore[arg-type]
        recon = ReconciliationEngine(cfg, db, client, alert_fn=_alert)
        res = await recon.reconcile(trigger="PERIODIC")

        assert res.ok is True
        assert res.manual_exits_detected == 1
        assert res.cancelled_orphaned_sl == 1
        assert "SL-ORD-1" in mock_api.cancelled_orders

        pos = db.fetch_one("SELECT * FROM positions WHERE symbol = 'NIFTY07JAN27P25600'")
        assert pos is not None and pos["status"] == "CLOSED"

        assert len(alerts) == 1
        assert "Manual broker exit detected" in alerts[0]
    finally:
        await db.close()
