"""Stage 1 dry-run verification suite: config, parsing, sizing, charges, and SQLite WAL."""

from __future__ import annotations

import asyncio
import sys
import tempfile
import threading
from datetime import date
from pathlib import Path

# Ensure project root is on sys.path when invoked as `python tests/test_stage1.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.broker.charges import (
    calculate_equity_delivery_charges,
    calculate_equity_intraday_charges,
    calculate_futures_charges,
    calculate_options_charges,
)
from app.config import calculate_lot_size, load_config
from app.db import Database
from app.parser.signal_parser import (
    ProductType,
    SignalAction,
    compute_max_buy_limit,
    parse_signal,
    validate_entry_ltp,
)


def test_config_loading() -> None:
    cfg = load_config(ROOT_DIR / ".env.example", require_secrets=False)
    assert cfg.paper_trade is True
    assert cfg.allow_bfo is False
    assert cfg.order_remarks == "TG_BOT1"
    assert cfg.grace_points == 0.0
    assert cfg.is_nse_holiday(date(2026, 1, 26)) is True
    assert cfg.is_nse_holiday(date(2026, 1, 27)) is False


def test_signal_parsing_and_pricing() -> None:
    # 1. Valid NIFTY BUY
    sig = parse_signal(
        "BUY NIFTY PE 25600\nEntry Range: ₹100 - ₹105\nStop Loss: ₹85\nTarget: ₹130"
    )
    assert sig.action == SignalAction.BUY
    assert sig.index_name == "NIFTY"
    assert sig.option_type == "PE"
    assert sig.strike == 25600
    assert sig.entry_low == 100.0
    assert sig.entry_high == 105.0
    assert sig.stop_loss == 85.0
    assert sig.target == 130.0
    assert sig.product == ProductType.INTRADAY

    # 2. Valid SENSEX BUY with "to" range
    sig_sx = parse_signal("BUY SENSEX CE 80500\n100 to 105\nSL: 80")
    assert sig_sx.action == SignalAction.BUY
    assert sig_sx.index_name == "SENSEX"
    assert sig_sx.option_type == "CE"
    assert sig_sx.strike == 80500

    # 3. Ignored indices
    for idx in ("BANKNIFTY", "FINNIFTY", "MIDCPNIFTY"):
        res = parse_signal(f"BUY {idx} CE 50000\n100 - 110\nSL: 80")
        assert res.action == SignalAction.IGNORE, f"{idx} should be ignored"

    # 4. Ad & milestone filtering (before BUY/EXIT regex)
    ad_msg = "JOIN our VIP channel https://t.me/example\nBUY NIFTY PE 25600\n100 - 105\nSL: 85"
    assert parse_signal(ad_msg).action == SignalAction.IGNORE
    assert parse_signal("NIFTY 25600 PE 220++ 🚀🔥").action == SignalAction.IGNORE

    # 5. Edited / missing SL / missing entry range -> REJECT
    assert parse_signal("BUY NIFTY PE 25600\n100 - 105\nSL: 85", is_edited=True).action == SignalAction.REJECT
    assert parse_signal("BUY NIFTY PE 25600\n100 - 105").action == SignalAction.REJECT
    assert parse_signal("BUY NIFTY PE 25600\nSL: 85").action == SignalAction.REJECT
    assert parse_signal("BUY NIFTY PE 25600\n100 - 105\nSL: 110").action == SignalAction.REJECT

    # 6. Exit via Update header and via reply_to_msg_id
    ex1 = parse_signal("Update on NIFTY PE 25600: book profits now")
    assert ex1.action == SignalAction.EXIT
    assert ex1.index_name == "NIFTY"

    ex2 = parse_signal("Cost to cost exit", reply_to_msg_id=4210)
    assert ex2.action == SignalAction.EXIT
    assert ex2.reply_to_msg_id == 4210

    ex3 = parse_signal("Book profit")
    assert ex3.action == SignalAction.IGNORE

    # 7. Entry limit pricing & lower-bound sanity check
    assert compute_max_buy_limit(105.0, grace_points=0.0, max_chase_pct=0.05) == 105.0
    assert compute_max_buy_limit(100.0, grace_points=10.0, max_chase_pct=0.05) == 105.0
    ok, _ = validate_entry_ltp(ltp=102.0, entry_low=100.0, max_buy_limit=105.0)
    assert ok is True
    ok_low, _ = validate_entry_ltp(ltp=79.0, entry_low=100.0, max_buy_limit=105.0)
    assert ok_low is False
    ok_high, _ = validate_entry_ltp(ltp=106.0, entry_low=100.0, max_buy_limit=105.0)
    assert ok_high is False


def test_risk_based_sizing() -> None:
    # Risk per lot = (105 - 85 + 2) * 75 = 1650 > 1500 -> 0 lots (skip)
    res_skip = calculate_lot_size(
        max_risk_per_trade=1500.0,
        available_capital=50000.0,
        max_lots_per_trade=2,
        entry_high=105.0,
        channel_sl=85.0,
        entry_slippage_buffer=2.0,
        lot_size=75,
    )
    assert res_skip.lots == 0

    # Risk per lot = (105 - 95 + 2) * 75 = 900 -> floor(2000/900) = 2 lots
    # Capital per lot = 105 * 75 = 7875 -> floor(50000/7875) = 6 lots -> capped at MAX_LOTS_PER_TRADE=2
    res_ok = calculate_lot_size(
        max_risk_per_trade=2000.0,
        available_capital=50000.0,
        max_lots_per_trade=2,
        entry_high=105.0,
        channel_sl=95.0,
        entry_slippage_buffer=2.0,
        lot_size=75,
    )
    assert res_ok.lots == 2
    assert res_ok.qty == 150
    assert res_ok.capital_required == 15750.0


def test_2026_charges_calculators() -> None:
    opt = calculate_options_charges(buy_price=100.0, sell_price=120.0, qty=75)
    assert opt.brokerage == 0.0
    assert opt.gross_pnl == 1500.0
    # Sell turnover = 9000 -> STT = 0.15% * 9000 = 13.50
    assert opt.stt == 13.50
    # Buy turnover = 7500 -> Stamp = 0.003% * 7500 = 0.225 -> 0.22 or 0.23
    assert opt.stamp_duty == round(7500 * 0.00003, 2)
    # Total turnover = 16500 -> Exchange txn = 0.03553% * 16500 = 5.86245 -> 5.86
    assert opt.exchange_txn == round(16500 * 0.0003553, 2)
    assert opt.dp_charge == 0.0
    assert opt.net_pnl < opt.gross_pnl

    fut = calculate_futures_charges(buy_price=25000.0, sell_price=25100.0, qty=75)
    assert fut.brokerage == 0.0
    assert fut.stt == round(25100.0 * 75 * 0.0002, 2)

    eq_del = calculate_equity_delivery_charges(buy_price=500.0, sell_price=520.0, qty=10)
    assert eq_del.brokerage == 0.0
    assert eq_del.dp_charge == 20.0
    assert eq_del.gst >= 3.60  # includes 18% GST on Rs 20 DP charge

    eq_intra = calculate_equity_intraday_charges(buy_price=500.0, sell_price=520.0, qty=10)
    assert eq_intra.brokerage == 0.0
    assert eq_intra.dp_charge == 0.0


async def _verify_db_async() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "tradebot.db"
        db = Database(db_path)
        await db.init()
        try:
            mode = db.fetch_one("PRAGMA journal_mode;")
            assert mode is not None and str(mode[0]).lower() == "wal"

            fk = db.fetch_one("PRAGMA foreign_keys;")
            assert fk is not None and int(fk[0]) == 1

            tables = {
                row["name"]
                for row in db.fetch_all(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
            expected_tables = {
                "signals",
                "processed_signals",
                "orders",
                "trades",
                "positions",
                "capital_reservations",
                "pnl_journal",
                "bot_events",
                "system_state",
            }
            assert expected_tables.issubset(tables), f"Missing tables: {expected_tables - tables}"

            await db.set_system_state("SAFE_MODE", "false")
            assert db.get_system_state("SAFE_MODE") == "false"

            # Simulate WebSocket thread pushing event via call_soon_threadsafe
            t = threading.Thread(
                target=db.push_event_threadsafe,
                args=("WS_TICK", "INFO", "Fresh tick received", {"ltp": 102.5}),
            )
            t.start()
            t.join()
            await asyncio.sleep(0.05)

            events = db.fetch_all("SELECT * FROM bot_events WHERE event_type='WS_TICK'")
            assert len(events) == 1
            assert events[0]["message"] == "Fresh tick received"
        finally:
            await db.close()


def test_sqlite_wal_and_threadsafe_writer() -> None:
    asyncio.run(_verify_db_async())


def main() -> None:
    tests = [
        ("Config Loading", test_config_loading),
        ("Signal Parsing & Pricing", test_signal_parsing_and_pricing),
        ("Risk-Based Lot Sizing", test_risk_based_sizing),
        ("2026 Flattrade Charges", test_2026_charges_calculators),
        ("SQLite WAL & Async Writer", test_sqlite_wal_and_threadsafe_writer),
    ]
    for name, fn in tests:
        fn()
        print(f"[PASS] {name}")
    print("\nAll Stage 1 checks passed.")


if __name__ == "__main__":
    main()
