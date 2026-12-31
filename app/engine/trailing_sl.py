"""Broker-side SL-LMT placement, fresh-LTP trailing SL, and escalation."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Optional

from app.broker.client import FlattradeClient, round_to_tick
from app.config import Config
from app.engine.executor import OrderExecutor
from app.engine.position_manager import PositionManager
from app.risk.circuit_breaker import CircuitBreaker

logger = logging.getLogger(__name__)

IST = timezone(timedelta(hours=5, minutes=30))


class TrailingSLManager:
    """Manages protective SL-LMT orders, trailing updates, and escalation."""

    def __init__(
        self,
        config: Config,
        client: FlattradeClient,
        executor: OrderExecutor,
        position_manager: PositionManager,
        circuit_breaker: CircuitBreaker,
    ) -> None:
        self.config = config
        self.client = client
        self.executor = executor
        self.position_manager = position_manager
        self.circuit_breaker = circuit_breaker

    async def place_initial_sl(
        self,
        *,
        symbol: str,
        ltp: float,
        tick_size: float = 0.05,
    ) -> bool:
        """Place broker-side SL-LMT for actual filled_qty.

        If rejected by Flattrade, trips SAFE_MODE and fires immediate marketable LMT exit.
        """
        pos = self.position_manager.get_position(symbol)
        if pos is None or pos.status != "OPEN":
            return False

        trigger_prc = round_to_tick(pos.sl_price, tick_size)
        limit_prc = round_to_tick(
            max(tick_size, trigger_prc - self.config.sl_trigger_buffer),
            tick_size,
        )

        res = await self.executor.place_order_checked(
            trade_id=pos.trade_id,
            exchange=pos.exchange,
            tsym=pos.symbol,
            qty=pos.filled_qty,  # Always actual filled_qty, never ordered_qty
            side="SELL",
            order_type="SL-LMT",
            product=pos.product,
            price=limit_prc,
            trigger_price=trigger_prc,
            tick_size=tick_size,
        )

        if res.status == "REJECTED" or not res.broker_order_id:
            await self.circuit_breaker.trip(
                f"Initial SL-LMT rejected for {symbol}: {res.reject_reason}",
                event_type="INITIAL_SL_REJECTED",
            )
            marketable_exit = round_to_tick(
                max(tick_size, ltp - self.config.sl_escalation_grace),
                tick_size,
            )
            await self.position_manager.exit_position(
                symbol=symbol,
                exit_limit_price=marketable_exit,
                reason="INITIAL_SL_REJECTED_EMERGENCY_EXIT",
                tick_size=tick_size,
            )
            return False

        await self.position_manager.set_sl_order(symbol, res.broker_order_id, trigger_prc)
        return True

    async def on_tick(
        self,
        *,
        symbol: str,
        ltp: float,
        tick_ts: Optional[float] = None,
        now_mono: Optional[float] = None,
        tick_size: float = 0.05,
    ) -> Optional[float]:
        """Update highest_price and trail SL upward on fresh LTP."""
        pos = self.position_manager.get_position(symbol)
        if pos is None or pos.status != "OPEN":
            return None

        now = now_mono if now_mono is not None else time.monotonic()
        if tick_ts is not None and (now - tick_ts) > self.config.websocket_stale_sec:
            return None

        if ltp > pos.highest_price:
            pos.highest_price = ltp

        if self.config.trail_distance <= 0:
            return None

        candidate_sl = round_to_tick(
            pos.highest_price - self.config.trail_distance,
            tick_size,
        )
        # Never lower sl_price; only trail upward while below current LTP
        if candidate_sl <= pos.sl_price or candidate_sl >= ltp:
            return None

        new_limit = round_to_tick(
            max(tick_size, candidate_sl - self.config.sl_trigger_buffer),
            tick_size,
        )
        if pos.sl_order_id:
            await self.client.modify_order(
                orderno=pos.sl_order_id,
                exchange=pos.exchange,
                tsym=pos.symbol,
                qty=pos.filled_qty,
                order_type="SL-LMT",
                price=new_limit,
                trigger_price=candidate_sl,
                tick_size=tick_size,
            )
            await self.position_manager.set_sl_order(symbol, pos.sl_order_id, candidate_sl)
        return candidate_sl

    async def check_sl_escalation(
        self,
        *,
        symbol: str,
        ltp: float,
        now_mono: Optional[float] = None,
        tick_size: float = 0.05,
    ) -> bool:
        """If triggered SL-LMT stays OPEN > SL_FILL_TIMEOUT_SEC, reprice to marketable LMT."""
        pos = self.position_manager.get_position(symbol)
        if pos is None or pos.status != "OPEN" or not pos.sl_order_id:
            return False

        hist = await self.client.single_order_history(pos.sl_order_id)
        if not hist:
            return False

        b_status = str(hist[0].get("status") or "").strip().upper()
        if b_status != "OPEN":
            pos.sl_triggered_at = None
            return False

        now = now_mono if now_mono is not None else time.monotonic()
        if pos.sl_triggered_at is None:
            pos.sl_triggered_at = now
            return False

        if (now - pos.sl_triggered_at) < self.config.sl_fill_timeout_sec:
            return False

        escalated_price = round_to_tick(
            max(tick_size, ltp - self.config.sl_escalation_grace),
            tick_size,
        )
        await self.client.modify_order(
            orderno=pos.sl_order_id,
            exchange=pos.exchange,
            tsym=pos.symbol,
            qty=pos.filled_qty,
            order_type="LMT",
            price=escalated_price,
            tick_size=tick_size,
        )
        logger.warning(
            "Escalated triggered SL-LMT %s for %s to marketable LMT %.2f",
            pos.sl_order_id,
            symbol,
            escalated_price,
        )
        return True

    async def check_force_squareoff(
        self,
        *,
        ltp_by_symbol: dict[str, float],
        now_ist: Optional[datetime] = None,
        tick_size: float = 0.05,
    ) -> list[str]:
        """Auto square-off INTRADAY ('I') positions at FORCE_SQUAREOFF_TIME (IST)."""
        current_ist = now_ist or datetime.now(IST)
        if current_ist.time().replace(tzinfo=None) < self.config.force_squareoff_time:
            return []

        exited: list[str] = []
        for pos in self.position_manager.list_open_positions():
            if pos.product != "I" or pos.status != "OPEN":
                continue
            ltp = ltp_by_symbol.get(pos.symbol, pos.avg_entry_price)
            exit_price = round_to_tick(
                max(tick_size, ltp - self.config.sl_escalation_grace),
                tick_size,
            )
            res = await self.position_manager.exit_position(
                symbol=pos.symbol,
                exit_limit_price=exit_price,
                reason="FORCE_SQUAREOFF",
                tick_size=tick_size,
            )
            if res.executed:
                exited.append(pos.symbol)
        return exited
