"""Telethon MTProto channel listener (no offline replay, reply-threaded exits)."""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timezone
from typing import Any, Optional

from app.broker.charges import calculate_options_charges
from app.broker.client import FlattradeClient, map_product_code, round_to_tick
from app.config import Config
from app.db import Database, utc_now_iso
from app.engine.capital_guard import CapitalGuard
from app.engine.executor import OrderExecutor
from app.engine.position_manager import PositionManager
from app.engine.trailing_sl import TrailingSLManager
from app.monitoring.alerts import TelegramAlerter
from app.monitoring.health import HealthMonitor
from app.parser.signal_parser import SignalAction, parse_signal
from app.risk.risk_manager import RiskManager

logger = logging.getLogger(__name__)


class UserListener:
    """Listens to SIGNAL_CHANNEL_ID via Telethon and routes BUY/EXIT signals."""

    def __init__(
        self,
        *,
        config: Config,
        db: Database,
        client: FlattradeClient,
        risk_manager: RiskManager,
        capital_guard: CapitalGuard,
        executor: OrderExecutor,
        position_manager: PositionManager,
        trailing_sl: TrailingSLManager,
        alerter: TelegramAlerter,
        health: HealthMonitor,
        startup_ts: Optional[datetime] = None,
    ) -> None:
        self.config = config
        self.db = db
        self.client = client
        self.risk_manager = risk_manager
        self.capital_guard = capital_guard
        self.executor = executor
        self.position_manager = position_manager
        self.trailing_sl = trailing_sl
        self.alerter = alerter
        self.health = health
        self.startup_ts = startup_ts or datetime.now(timezone.utc)
        self._msg_to_symbol: dict[int, str] = {}
        self._tg_client: Any = None

    async def start(self) -> None:
        """Start Telethon MTProto client and register channel handlers."""
        from telethon import TelegramClient, events  # type: ignore

        self.startup_ts = datetime.now(timezone.utc)
        tg = TelegramClient(
            self.config.telegram_session_name,
            self.config.telegram_api_id,
            self.config.telegram_api_hash,
        )
        self._tg_client = tg

        @tg.on(events.NewMessage(chats=self.config.signal_channel_id))
        async def _on_new(event: Any) -> None:
            msg = event.message
            await self.handle_message(
                msg_id=int(msg.id),
                channel_id=int(self.config.signal_channel_id),
                text=msg.raw_text or "",
                msg_ts=msg.date,
                is_edited=False,
                reply_to_msg_id=msg.reply_to_msg_id,
            )

        @tg.on(events.MessageEdited(chats=self.config.signal_channel_id))
        async def _on_edit(event: Any) -> None:
            msg = event.message
            await self.handle_message(
                msg_id=int(msg.id),
                channel_id=int(self.config.signal_channel_id),
                text=msg.raw_text or "",
                msg_ts=msg.date,
                is_edited=True,
                reply_to_msg_id=msg.reply_to_msg_id,
            )

        await tg.start(phone=self.config.telegram_phone)
        logger.info("Telethon user_listener started for channel %s", self.config.signal_channel_id)

    async def stop(self) -> None:
        if self._tg_client is not None:
            await self._tg_client.disconnect()
            self._tg_client = None

    async def handle_message(
        self,
        *,
        msg_id: int,
        channel_id: int,
        text: str,
        msg_ts: datetime,
        is_edited: bool = False,
        reply_to_msg_id: Optional[int] = None,
    ) -> str:
        """Process a single channel message. Returns status string for observability/testing."""
        if msg_ts.tzinfo is None:
            msg_ts = msg_ts.replace(tzinfo=timezone.utc)

        # 1. No offline replay
        if msg_ts < self.startup_ts:
            return "IGNORED_OFFLINE_REPLAY"

        # 2. Ignore edited messages for already-processed/filled trades
        existing = self.db.fetch_one(
            "SELECT status FROM processed_signals WHERE msg_id = ?", (msg_id,)
        )
        if is_edited and existing is not None:
            return "IGNORED_EDITED_FILLED"
        if not is_edited and existing is not None:
            return "IGNORED_DUPLICATE"

        parsed = parse_signal(
            text,
            is_edited=is_edited,
            reply_to_msg_id=reply_to_msg_id,
        )

        if parsed.action in (SignalAction.IGNORE, SignalAction.REJECT):
            return f"{parsed.action.value}:{parsed.reason}"

        if parsed.action == SignalAction.BUY:
            return await self._handle_buy(
                msg_id=msg_id,
                channel_id=channel_id,
                raw_text=text,
                msg_ts=msg_ts,
                parsed=parsed,
            )

        if parsed.action == SignalAction.EXIT:
            return await self._handle_exit(parsed=parsed)

        return "IGNORED"

    async def _handle_buy(
        self,
        *,
        msg_id: int,
        channel_id: int,
        raw_text: str,
        msg_ts: datetime,
        parsed: Any,
    ) -> str:
        try:
            contract = await self.client.resolve_option_contract(
                parsed.index_name, parsed.strike, parsed.option_type
            )
        except Exception as exc:
            logger.warning("Contract resolution failed for msg_id=%s: %s", msg_id, exc)
            return f"REJECTED:Contract lookup failed ({exc})"

        decision = await self.risk_manager.approve_entry(
            signal=parsed,
            symbol=contract.tsym,
            msg_id=msg_id,
            channel_id=channel_id,
            raw_text=raw_text,
            signal_ts=msg_ts,
            require_fresh_ws=not self.config.paper_trade,
            realized_pnl_today=self.health.get_daily_realized_pnl(),
            unrealized_pnl=self.health.get_unrealized_pnl(),
        )
        if not decision.approved:
            return f"REJECTED:{decision.reason}"

        # Fetch live quote or fallback to entry_high in paper mode
        ltp = parsed.entry_high
        try:
            q = await self.client.get_quotes(contract.exchange, contract.token)
            if isinstance(q, dict) and q.get("lp"):
                ltp = float(q["lp"])
        except Exception:
            if not self.config.paper_trade:
                return "REJECTED:Failed to fetch live quote"

        broker_free_cash = self.config.total_capital
        try:
            lim = await self.client.get_limits()
            if isinstance(lim, dict) and lim.get("cash"):
                broker_free_cash = float(lim["cash"])
        except Exception:
            pass

        res = await self.capital_guard.size_and_reserve(
            symbol=contract.tsym,
            entry_low=parsed.entry_low,
            entry_high=parsed.entry_high,
            channel_sl=parsed.stop_loss,
            ltp=ltp,
            lot_size=contract.lot_size,
            tick_size=contract.tick_size,
            broker_free_cash=broker_free_cash,
        )
        if not res.approved or res.sizing is None or res.reservation_id is None:
            return f"SKIPPED:{res.reason}"

        now = utc_now_iso()

        def _create_trade(conn: sqlite3.Connection) -> int:
            cur = conn.execute(
                """
                INSERT INTO trades (
                    symbol, exchange, index_name, option_type, strike, qty,
                    initial_sl, current_sl, target, status, remarks, opened_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?, ?)
                """,
                (
                    contract.tsym,
                    contract.exchange,
                    parsed.index_name,
                    parsed.option_type,
                    parsed.strike,
                    res.sizing.qty,
                    parsed.stop_loss,
                    parsed.stop_loss,
                    parsed.target,
                    self.config.order_remarks,
                    now,
                ),
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO processed_signals (msg_id, channel_id, status, processed_at)
                VALUES (?, ?, 'ACCEPTED', ?)
                """,
                (msg_id, channel_id, now),
            )
            return int(cur.lastrowid)

        trade_id = await self.db.execute_write(_create_trade)
        await self.capital_guard.attach_trade_id(res.reservation_id, trade_id)
        self._msg_to_symbol[msg_id] = contract.tsym

        entry_res = await self.executor.submit_and_monitor_entry(
            trade_id=trade_id,
            exchange=contract.exchange,
            tsym=contract.tsym,
            qty=res.sizing.qty,
            price=res.max_buy_limit,
            product=parsed.product,
            tick_size=contract.tick_size,
            reservation_id=res.reservation_id,
        )

        if entry_res.filled_qty <= 0:
            return f"ENTRY_NOT_FILLED:{entry_res.status}"

        prd = map_product_code(parsed.product, contract.exchange)
        await self.position_manager.open_position(
            trade_id=trade_id,
            symbol=contract.tsym,
            exchange=contract.exchange,
            product=prd,
            filled_qty=entry_res.filled_qty,
            avg_entry_price=entry_res.avg_fill_price or res.max_buy_limit,
            sl_price=parsed.stop_loss,
            target_price=parsed.target,
            telegram_msg_id=msg_id,
        )

        if entry_res.filled_qty < entry_res.ordered_qty:
            await self.alerter.send_partial_fill(
                tsym=contract.tsym,
                filled_qty=entry_res.filled_qty,
                ordered_qty=entry_res.ordered_qty,
                avg_price=entry_res.avg_fill_price,
            )

        sl_ok = await self.trailing_sl.place_initial_sl(
            symbol=contract.tsym,
            ltp=entry_res.avg_fill_price or ltp,
            tick_size=contract.tick_size,
        )
        if sl_ok:
            await self.alerter.send_order_placed(
                tsym=contract.tsym,
                prd=prd,
                qty=entry_res.filled_qty,
                lots=res.sizing.lots,
                entry_price=entry_res.avg_fill_price or res.max_buy_limit,
                cap_limit=res.max_buy_limit,
                sl_price=parsed.stop_loss,
                target_price=parsed.target,
                capital_used=res.sizing.capital_required,
            )
        return f"FILLED:{contract.tsym}"

    async def _handle_exit(self, *, parsed: Any) -> str:
        target_symbol: Optional[str] = None
        if parsed.reply_to_msg_id is not None:
            target_symbol = self._msg_to_symbol.get(parsed.reply_to_msg_id)
            if target_symbol is None:
                # Fallback: match open position by telegram_msg_id
                for pos in self.position_manager.list_open_positions():
                    if pos.telegram_msg_id == parsed.reply_to_msg_id:
                        target_symbol = pos.symbol
                        break

        if target_symbol is None and parsed.index_name:
            for pos in self.position_manager.list_open_positions():
                if pos.symbol.startswith(parsed.index_name):
                    if parsed.strike and str(parsed.strike) not in pos.symbol:
                        continue
                    target_symbol = pos.symbol
                    break

        if target_symbol is None:
            return "EXIT_NO_MATCHING_POSITION"

        pos = self.position_manager.get_position(target_symbol)
        if pos is None:
            return "EXIT_NO_MATCHING_POSITION"

        ltp = self.health.ltp_by_symbol.get(target_symbol, pos.avg_entry_price)
        exit_price = round_to_tick(max(0.05, ltp - self.config.sl_escalation_grace), 0.05)
        ex_res = await self.position_manager.exit_position(
            symbol=target_symbol,
            exit_limit_price=exit_price,
            reason="CHANNEL_EXIT",
        )
        if ex_res.executed and ex_res.net_pnl is not None:
            bd = calculate_options_charges(
                buy_price=pos.avg_entry_price,
                sell_price=exit_price,
                qty=pos.filled_qty,
            )
            await self.alerter.send_pnl_receipt(
                tsym=target_symbol,
                qty=pos.filled_qty,
                entry_price=pos.avg_entry_price,
                exit_price=exit_price,
                gross_pnl=bd.gross_pnl,
                charges=bd.total_charges,
                net_pnl=ex_res.net_pnl,
                reason="CHANNEL_EXIT",
            )
        return f"EXIT:{target_symbol}" if ex_res.executed else f"EXIT_SKIPPED:{ex_res.reason}"
