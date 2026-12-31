"""Position lifecycle manager with double-exit prevention lock and P&L accounting."""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from app.broker.charges import calculate_options_charges
from app.broker.client import FlattradeClient, round_to_tick
from app.config import Config
from app.db import Database, utc_now_iso
from app.engine.executor import OrderExecutor

logger = logging.getLogger(__name__)

IST = timezone(timedelta(hours=5, minutes=30))


@dataclass(slots=True)
class PositionState:
    """In-memory view of an active or closing position."""

    trade_id: int
    symbol: str
    exchange: str
    product: str
    filled_qty: int
    avg_entry_price: float
    sl_price: float
    highest_price: float
    sl_order_id: Optional[str] = None
    target_price: Optional[float] = None
    telegram_msg_id: Optional[int] = None
    status: str = "OPEN"
    exit_reason: Optional[str] = None
    sl_triggered_at: Optional[float] = None


@dataclass(frozen=True, slots=True)
class ExitResult:
    """Result of PositionManager.exit_position()."""

    executed: bool
    reason: str
    remaining_qty: int
    filled_sl_qty: int
    exit_order_id: Optional[str] = None
    net_pnl: Optional[float] = None


class PositionManager:
    """Owns position state transitions and enforces the double-exit lock."""

    def __init__(
        self,
        config: Config,
        db: Database,
        client: FlattradeClient,
        executor: OrderExecutor,
    ) -> None:
        self.config = config
        self.db = db
        self.client = client
        self.executor = executor
        self._positions: dict[str, PositionState] = {}
        self._exit_locks: dict[str, asyncio.Lock] = {}

    def get_position(self, symbol: str) -> Optional[PositionState]:
        return self._positions.get(symbol)

    def list_open_positions(self) -> list[PositionState]:
        return [
            p
            for p in self._positions.values()
            if p.status in {"OPEN", "EXIT_PENDING", "PARTIALLY_EXITED"}
        ]

    def _get_lock(self, symbol: str) -> asyncio.Lock:
        if symbol not in self._exit_locks:
            self._exit_locks[symbol] = asyncio.Lock()
        return self._exit_locks[symbol]

    async def open_position(
        self,
        *,
        trade_id: int,
        symbol: str,
        exchange: str,
        product: str,
        filled_qty: int,
        avg_entry_price: float,
        sl_price: float,
        target_price: Optional[float] = None,
        telegram_msg_id: Optional[int] = None,
    ) -> PositionState:
        """Persist a newly filled position as OPEN."""
        if filled_qty <= 0:
            raise ValueError("Cannot open position with filled_qty <= 0")

        now = utc_now_iso()

        def _tx(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                INSERT INTO positions (
                    symbol, trade_id, exchange, product, qty, entry_price,
                    current_sl, sl_order_id, target, status, remarks, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, 'OPEN', ?, ?)
                ON CONFLICT(symbol) DO UPDATE SET
                    trade_id = excluded.trade_id,
                    qty = excluded.qty,
                    entry_price = excluded.entry_price,
                    current_sl = excluded.current_sl,
                    target = excluded.target,
                    status = 'OPEN',
                    updated_at = excluded.updated_at
                """,
                (
                    symbol,
                    trade_id,
                    exchange,
                    product,
                    filled_qty,
                    avg_entry_price,
                    sl_price,
                    target_price,
                    self.config.order_remarks,
                    now,
                ),
            )
            conn.execute(
                """
                UPDATE trades
                SET qty = ?, entry_price = ?, status = 'OPEN'
                WHERE id = ?
                """,
                (filled_qty, avg_entry_price, trade_id),
            )

        await self.db.execute_write(_tx)
        state = PositionState(
            trade_id=trade_id,
            symbol=symbol,
            exchange=exchange,
            product=product,
            filled_qty=filled_qty,
            avg_entry_price=avg_entry_price,
            sl_price=sl_price,
            highest_price=avg_entry_price,
            target_price=target_price,
            telegram_msg_id=telegram_msg_id,
            status="OPEN",
        )
        self._positions[symbol] = state
        return state

    async def set_sl_order(
        self, symbol: str, sl_order_id: str, sl_price: Optional[float] = None
    ) -> None:
        """Record active broker-side SL-LMT order ID and optional updated SL price."""
        pos = self._positions.get(symbol)
        if pos is not None:
            pos.sl_order_id = sl_order_id
            if sl_price is not None:
                pos.sl_price = sl_price

        now = utc_now_iso()

        def _tx(conn: sqlite3.Connection) -> None:
            if sl_price is not None:
                conn.execute(
                    "UPDATE positions SET sl_order_id = ?, current_sl = ?, updated_at = ? WHERE symbol = ?",
                    (sl_order_id, sl_price, now, symbol),
                )
                conn.execute(
                    "UPDATE trades SET current_sl = ? WHERE id = (SELECT trade_id FROM positions WHERE symbol = ?)",
                    (sl_price, symbol),
                )
            else:
                conn.execute(
                    "UPDATE positions SET sl_order_id = ?, updated_at = ? WHERE symbol = ?",
                    (sl_order_id, now, symbol),
                )

        await self.db.execute_write(_tx)

    async def exit_position(
        self,
        *,
        symbol: str,
        exit_limit_price: float,
        reason: str,
        tick_size: float = 0.05,
        sl_poll_attempts: int = 10,
        sl_poll_interval: float = 0.2,
    ) -> ExitResult:
        """Exit a position safely with double-exit lock and SL-LMT cancellation."""
        lock = self._get_lock(symbol)
        async with lock:
            pos = self._positions.get(symbol)
            if pos is None or pos.status in {"EXIT_PENDING", "CLOSED"}:
                return ExitResult(
                    executed=False,
                    reason=f"Concurrent/invalid exit ignored (status={pos.status if pos else 'MISSING'})",
                    remaining_qty=0,
                    filled_sl_qty=0,
                )

            # 1. Atomically transition to EXIT_PENDING in SQLite
            now = utc_now_iso()

            def _mark_exit_pending(conn: sqlite3.Connection) -> int:
                cur = conn.execute(
                    """
                    UPDATE positions
                    SET status = 'EXIT_PENDING', updated_at = ?
                    WHERE symbol = ? AND status IN ('OPEN', 'PARTIALLY_EXITED')
                    """,
                    (now, symbol),
                )
                return cur.rowcount

            updated_rows = await self.db.execute_write(_mark_exit_pending)
            if updated_rows == 0:
                return ExitResult(
                    executed=False,
                    reason="Position already EXIT_PENDING or CLOSED in DB",
                    remaining_qty=0,
                    filled_sl_qty=0,
                )

            pos.status = "EXIT_PENDING"
            pos.exit_reason = reason

            # 2. Cancel active broker-side SL-LMT and poll single_order_history()
            filled_sl_qty = 0
            sl_avg_price = pos.sl_price
            if pos.sl_order_id:
                try:
                    await self.client.cancel_order(pos.sl_order_id)
                except Exception as exc:
                    logger.warning("Cancel SL %s error: %s", pos.sl_order_id, exc)

                for _ in range(sl_poll_attempts):
                    hist = await self.client.single_order_history(pos.sl_order_id)
                    if hist:
                        latest = hist[0]
                        b_status = str(latest.get("status") or "").strip().upper()
                        filled_sl_qty = int(float(latest.get("fillshares") or 0))
                        if latest.get("avgprc"):
                            sl_avg_price = float(latest["avgprc"])
                        if b_status in {"CANCELED", "CANCELLED", "COMPLETE", "REJECTED"}:
                            break
                    await asyncio.sleep(sl_poll_interval)

            # 3. Compute remaining_qty = entry_qty - filled_sl_qty
            remaining_qty = max(0, pos.filled_qty - filled_sl_qty)
            if remaining_qty == 0:
                net_pnl = await self._finalize_closed_position(
                    pos=pos,
                    exit_price=sl_avg_price,
                    reason=f"{reason} (SL filled)",
                )
                return ExitResult(
                    executed=True,
                    reason="Closed via existing SL-LMT fill",
                    remaining_qty=0,
                    filled_sl_qty=filled_sl_qty,
                    net_pnl=net_pnl,
                )

            # 4. Submit exit LMT sell for remaining_qty only
            rounded_exit = round_to_tick(max(tick_size, exit_limit_price), tick_size)
            exit_res = await self.executor.place_order_checked(
                trade_id=pos.trade_id,
                exchange=pos.exchange,
                tsym=pos.symbol,
                qty=remaining_qty,
                side="SELL",
                order_type="LMT",
                product=pos.product,
                price=rounded_exit,
                tick_size=tick_size,
            )

            # Check fill status (in paper trade LMT fills immediately; in live poll history)
            exit_filled = exit_res.filled_qty
            exit_avg_price = exit_res.avg_fill_price or rounded_exit
            if exit_res.broker_order_id and exit_filled == 0 and exit_res.status == "ACKNOWLEDGED":
                hist = await self.client.single_order_history(exit_res.broker_order_id)
                if hist:
                    latest = hist[0]
                    exit_filled = int(float(latest.get("fillshares") or 0))
                    if latest.get("avgprc"):
                        exit_avg_price = float(latest["avgprc"])

            total_exited = filled_sl_qty + exit_filled
            if total_exited >= pos.filled_qty:
                weighted_exit = (
                    ((filled_sl_qty * sl_avg_price) + (exit_filled * exit_avg_price))
                    / pos.filled_qty
                )
                net_pnl = await self._finalize_closed_position(
                    pos=pos,
                    exit_price=weighted_exit,
                    reason=reason,
                )
                return ExitResult(
                    executed=True,
                    reason=reason,
                    remaining_qty=0,
                    filled_sl_qty=filled_sl_qty,
                    exit_order_id=exit_res.broker_order_id,
                    net_pnl=net_pnl,
                )

            # Partial exit -> mark PARTIALLY_EXITED / RECOVERY_REQUIRED
            pos.status = "PARTIALLY_EXITED"
            await self.db.execute_write(
                lambda conn: conn.execute(
                    "UPDATE positions SET status = 'PARTIALLY_EXITED', updated_at = ? WHERE symbol = ?",
                    (utc_now_iso(), symbol),
                )
            )
            return ExitResult(
                executed=True,
                reason=f"Partial exit ({total_exited}/{pos.filled_qty})",
                remaining_qty=pos.filled_qty - total_exited,
                filled_sl_qty=filled_sl_qty,
                exit_order_id=exit_res.broker_order_id,
            )

    async def _finalize_closed_position(
        self,
        *,
        pos: PositionState,
        exit_price: float,
        reason: str,
    ) -> float:
        charges_bd = calculate_options_charges(
            buy_price=pos.avg_entry_price,
            sell_price=exit_price,
            qty=pos.filled_qty,
        )
        now = utc_now_iso()
        trade_date_ist = datetime.now(IST).date().isoformat()

        def _tx(conn: sqlite3.Connection) -> None:
            conn.execute(
                "UPDATE positions SET status = 'CLOSED', updated_at = ? WHERE symbol = ?",
                (now, pos.symbol),
            )
            conn.execute(
                """
                UPDATE trades
                SET exit_price = ?, status = 'CLOSED', gross_pnl = ?, charges = ?, net_pnl = ?, closed_at = ?
                WHERE id = ?
                """,
                (
                    round(exit_price, 2),
                    charges_bd.gross_pnl,
                    charges_bd.total_charges,
                    charges_bd.net_pnl,
                    now,
                    pos.trade_id,
                ),
            )
            conn.execute(
                """
                INSERT INTO pnl_journal (
                    trade_id, trade_date, symbol, qty, entry_price, exit_price,
                    gross_pnl, charges, net_pnl, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pos.trade_id,
                    trade_date_ist,
                    pos.symbol,
                    pos.filled_qty,
                    pos.avg_entry_price,
                    round(exit_price, 2),
                    charges_bd.gross_pnl,
                    charges_bd.total_charges,
                    charges_bd.net_pnl,
                    now,
                ),
            )
            conn.execute(
                """
                INSERT INTO bot_events (event_type, severity, message, details_json, created_at)
                VALUES ('POSITION_CLOSED', 'INFO', ?, NULL, ?)
                """,
                (f"{pos.symbol} closed ({reason}): net_pnl={charges_bd.net_pnl:.2f}", now),
            )

        await self.db.execute_write(_tx)
        pos.status = "CLOSED"
        return charges_bd.net_pnl
