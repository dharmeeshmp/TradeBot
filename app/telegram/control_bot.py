"""Admin-locked @BotFather command controller for flattrade_bot."""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import requests

from app.broker.client import FlattradeClient, round_to_tick
from app.config import Config
from app.db import Database, utc_now_iso
from app.engine.position_manager import PositionManager, PositionState
from app.engine.reconciliation import ReconciliationEngine, _is_tg_order
from app.monitoring.alerts import TelegramAlerter
from app.monitoring.health import HealthMonitor
from app.risk.circuit_breaker import CircuitBreaker

logger = logging.getLogger(__name__)

IST = timezone(timedelta(hours=5, minutes=30))


class ControlBot:
    """Telegram Bot API command handler strictly locked to ADMIN_USER_ID."""

    def __init__(
        self,
        *,
        config: Config,
        db: Database,
        client: FlattradeClient,
        reconciliation: ReconciliationEngine,
        position_manager: PositionManager,
        circuit_breaker: CircuitBreaker,
        health: HealthMonitor,
        alerter: TelegramAlerter,
    ) -> None:
        self.config = config
        self.db = db
        self.client = client
        self.reconciliation = reconciliation
        self.position_manager = position_manager
        self.circuit_breaker = circuit_breaker
        self.health = health
        self.alerter = alerter
        self._stop_event = asyncio.Event()
        self._poll_task: Optional[asyncio.Task[None]] = None
        self._offset: int = 0

    def start(self, loop: Optional[asyncio.AbstractEventLoop] = None) -> None:
        target_loop = loop or asyncio.get_running_loop()
        self._stop_event.clear()
        self._poll_task = target_loop.create_task(
            self._poll_loop(), name="control-bot-poll"
        )

    async def stop(self) -> None:
        self._stop_event.set()
        if self._poll_task is not None:
            self._poll_task.cancel()
            try:
                await self._poll_task
            except asyncio.CancelledError:
                pass
            self._poll_task = None

    async def _poll_loop(self) -> None:
        token = self.config.control_bot_token
        if not token:
            return
        url = f"https://api.telegram.org/bot{token}/getUpdates"
        while not self._stop_event.is_set():
            try:
                resp = await asyncio.to_thread(
                    requests.get,
                    url,
                    params={"offset": self._offset, "timeout": 20},
                    timeout=25,
                )
                if resp.ok:
                    data = resp.json()
                    for upd in data.get("result", []):
                        self._offset = int(upd["update_id"]) + 1
                        msg = upd.get("message") or {}
                        sender_id = int((msg.get("from") or {}).get("id") or 0)
                        text = str(msg.get("text") or "").strip()
                        if text.startswith("/"):
                            reply = await self.handle_command(sender_id, text)
                            if reply:
                                await self.alerter.send_message(reply)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("ControlBot poll error: %s", exc)
                await asyncio.sleep(3.0)

    async def handle_command(self, sender_id: int, text: str) -> Optional[str]:
        """Dispatch an admin command. Silently returns None for non-admin users."""
        if int(sender_id) != int(self.config.admin_user_id):
            return None

        parts = text.strip().split()
        if not parts:
            return None
        cmd = parts[0].split("@")[0].lower()
        args = parts[1:]

        if cmd == "/status":
            return self._cmd_status()
        if cmd == "/health":
            return self.health.format_health_text()
        if cmd == "/positions":
            return self._cmd_positions()
        if cmd == "/orders":
            return self._cmd_orders()
        if cmd == "/pnl":
            return self._cmd_pnl()
        if cmd == "/starttrading":
            return await self._cmd_starttrading()
        if cmd == "/notradetoday":
            return await self._cmd_notradetoday()
        if cmd == "/pause":
            return await self._cmd_pause()
        if cmd == "/resume":
            return await self._cmd_resume()
        if cmd == "/setcapital":
            return await self._cmd_setcapital(args)
        if cmd == "/setgrace":
            return await self._cmd_setgrace(args)
        if cmd == "/setsl":
            return await self._cmd_setsl(args)
        if cmd == "/settarget":
            return await self._cmd_settarget(args)
        if cmd == "/kill":
            return await self._cmd_kill()
        return f"Unknown command: `{cmd}`"

    def _cmd_status(self) -> str:
        s = self.health.get_health_summary()
        return (
            f"*Status*\n"
            f"Mode: `{'PAPER' if s['paper_trade'] else 'LIVE'}` | "
            f"Trading: `{'ENABLED' if s['trading_enabled'] else 'PAUSED'}`\n"
            f"SAFE_MODE: `{'ACTIVE' if s['safe_mode'] else 'OFF'}`\n"
            f"Capital Avail/Res: `Rs {s['available_capital']:,.2f}` / `Rs {s['reserved_capital']:,.2f}`\n"
            f"Grace: `{self.config.grace_points:.2f}` pts | Open Positions: `{s['open_positions']}`\n"
            f"MTM: `Rs {s['unrealized_pnl']:,.2f}` | Realized: `Rs {s['realized_pnl_today']:,.2f}`"
        )

    def _cmd_positions(self) -> str:
        open_pos = self.position_manager.list_open_positions()
        if not open_pos:
            return "*Positions:* None open."
        lines = ["*Open Positions (TG_):*"]
        for p in open_pos:
            ltp = self.health.ltp_by_symbol.get(p.symbol, p.avg_entry_price)
            mtm = (ltp - p.avg_entry_price) * p.filled_qty
            lines.append(
                f"- `{p.symbol}` ({p.product}) qty=`{p.filled_qty}` "
                f"entry=`{p.avg_entry_price:.2f}` sl=`{p.sl_price:.2f}` "
                f"tgt=`{p.target_price or '-'}` mtm=`Rs {mtm:,.2f}`"
            )
        return "\n".join(lines)

    def _cmd_orders(self) -> str:
        rows = self.db.fetch_all(
            "SELECT id, broker_order_id, symbol, side, order_type, qty, price, status "
            "FROM orders WHERE status IN ('CREATED','SUBMITTED','ACKNOWLEDGED','CANCEL_PENDING','UNKNOWN','TRIGGER_PENDING')"
        )
        if not rows:
            return "*Orders:* No pending TG_ orders."
        lines = ["*Pending Orders (TG_):*"]
        for r in rows:
            lines.append(
                f"- `{r['symbol']}` {r['side']} {r['order_type']} qty=`{r['qty']}` "
                f"prc=`{r['price']}` status=`{r['status']}` id=`{r['broker_order_id'] or r['id']}`"
            )
        return "\n".join(lines)

    def _cmd_pnl(self) -> str:
        realized = self.health.get_daily_realized_pnl()
        unrealized = self.health.get_unrealized_pnl()
        return (
            f"*Daily P&L*\n"
            f"Realized (Net): `Rs {realized:,.2f}`\n"
            f"Unrealized (MTM): `Rs {unrealized:,.2f}`\n"
            f"Total: `Rs {realized + unrealized:,.2f}`"
        )

    async def _cmd_starttrading(self) -> str:
        if self.circuit_breaker.is_safe_mode():
            return "Cannot start trading: `SAFE_MODE` is active. Run `/resume` after fixing."
        recon = await self.reconciliation.reconcile(trigger="STARTTRADING")
        if not recon.ok:
            return f"Reconciliation failed; `SAFE_MODE` active: {'; '.join(recon.mismatches)}"
        await self.db.set_system_state("TRADING_ENABLED", "true")
        await self.db.set_system_state("NO_TRADE_DATE", "")
        return "Trading *ENABLED* (reconciliation clean)."

    async def _cmd_notradetoday(self) -> str:
        today = datetime.now(IST).date().isoformat()
        await self.db.set_system_state("TRADING_ENABLED", "false")
        await self.db.set_system_state("NO_TRADE_DATE", today)
        return f"New entries *DISABLED* for `{today}`. Existing SL/trailing remain active."

    async def _cmd_pause(self) -> str:
        await self.db.set_system_state("TRADING_ENABLED", "false")
        return "New entries *PAUSED*. Existing SL/trailing remain active."

    async def _cmd_resume(self) -> str:
        recon = await self.reconciliation.reconcile(trigger="RESUME")
        if not recon.ok:
            return f"Resume blocked: reconciliation failed ({'; '.join(recon.mismatches)})"
        if self.circuit_breaker.is_safe_mode():
            ok, msg = await self.circuit_breaker.authorize_recovery(
                reconciliation_ok=True, operator="ADMIN(/resume)"
            )
            if not ok:
                return msg
        await self.db.set_system_state("TRADING_ENABLED", "true")
        await self.db.set_system_state("NO_TRADE_DATE", "")
        return "Trading *RESUMED* after clean reconciliation."

    async def _cmd_setcapital(self, args: list[str]) -> str:
        if len(args) != 1:
            return "Usage: `/setcapital <amount>`"
        try:
            amt = float(args[0])
        except ValueError:
            return "Invalid amount."
        if amt <= 0:
            return "Capital must be > 0."
        self.config.total_capital = amt
        await self.db.set_system_state("MAX_BOT_CAPITAL", f"{amt:.2f}")
        return f"Updated `MAX_BOT_CAPITAL` to `Rs {amt:,.2f}`."

    async def _cmd_setgrace(self, args: list[str]) -> str:
        if len(args) != 1:
            return "Usage: `/setgrace <points>` (0.0 to 15.0)"
        try:
            pts = float(args[0])
        except ValueError:
            return "Invalid grace points."
        if not (0.0 <= pts <= 15.0):
            return "Grace points must be between `0.0` and `15.0`."
        self.config.grace_points = pts
        await self.db.set_system_state("GRACE_POINTS", f"{pts:.2f}")
        return f"Updated `GRACE_POINTS` to `{pts:.2f}` pts."

    def _resolve_target_position(self, args: list[str]) -> tuple[Optional[PositionState], Optional[float], str]:
        open_pos = self.position_manager.list_open_positions()
        if not open_pos:
            return None, None, "No open positions."
        if len(args) == 1:
            if len(open_pos) != 1:
                return None, None, "Multiple positions open; specify `[symbol] <price>`."
            try:
                return open_pos[0], float(args[0]), "OK"
            except ValueError:
                return None, None, "Invalid price."
        if len(args) == 2:
            sym = args[0].strip().upper()
            try:
                prc = float(args[1])
            except ValueError:
                return None, None, "Invalid price."
            pos = self.position_manager.get_position(sym)
            if pos is None or pos.status not in {"OPEN", "PARTIALLY_EXITED"}:
                return None, None, f"No open position for `{sym}`."
            return pos, prc, "OK"
        return None, None, "Invalid arguments."

    async def _cmd_setsl(self, args: list[str]) -> str:
        pos, new_sl, err = self._resolve_target_position(args)
        if pos is None or new_sl is None:
            return err

        ltp = self.health.ltp_by_symbol.get(pos.symbol, pos.avg_entry_price)
        if new_sl <= 0 or new_sl >= ltp:
            return f"Invalid SL `{new_sl:.2f}`: must be > 0 and < LTP (`{ltp:.2f}`)."

        tick = 0.05
        trig = round_to_tick(new_sl, tick)
        lim = round_to_tick(max(tick, trig - self.config.sl_trigger_buffer), tick)

        if pos.sl_order_id:
            resp = await self.client.modify_order(
                orderno=pos.sl_order_id,
                exchange=pos.exchange,
                tsym=pos.symbol,
                qty=pos.filled_qty,
                order_type="SL-LMT",
                price=lim,
                trigger_price=trig,
                tick_size=tick,
            )
            if isinstance(resp, dict) and resp.get("stat") != "Ok":
                return f"Broker rejected SL modify: {resp.get('emsg', 'Unknown error')}"
            await self.position_manager.set_sl_order(pos.symbol, pos.sl_order_id, trig)
        else:
            pos.sl_price = trig

        return f"Updated SL-LMT for `{pos.symbol}` to `Rs {trig:.2f}` (broker + DB synced)."

    async def _cmd_settarget(self, args: list[str]) -> str:
        pos, new_tgt, err = self._resolve_target_position(args)
        if pos is None or new_tgt is None:
            return err

        ltp = self.health.ltp_by_symbol.get(pos.symbol, pos.avg_entry_price)
        if new_tgt <= ltp:
            return f"Invalid target `{new_tgt:.2f}`: must be > LTP (`{ltp:.2f}`)."

        pos.target_price = round_to_tick(new_tgt, 0.05)
        now = utc_now_iso()

        def _tx(conn: sqlite3.Connection) -> None:
            conn.execute(
                "UPDATE positions SET target = ?, updated_at = ? WHERE symbol = ?",
                (pos.target_price, now, pos.symbol),
            )
            conn.execute(
                "UPDATE trades SET target = ? WHERE id = ?",
                (pos.target_price, pos.trade_id),
            )

        await self.db.execute_write(_tx)
        return f"Updated target for `{pos.symbol}` to `Rs {pos.target_price:.2f}`."

    async def _cmd_kill(self) -> str:
        """Emergency flatten for TG_-owned orders & positions only (never terminates process)."""
        # 1. Disable new entries
        await self.db.set_system_state("TRADING_ENABLED", "false")

        # 2. Cancel TG_ pending entry orders (never touch ALGO_ orders)
        cancelled_entries = 0
        try:
            ob = await self.client.get_order_book()
            for o in ob:
                if not _is_tg_order(o, self.config.order_remarks):
                    continue
                st = str(o.get("status") or "").upper()
                if st in {"OPEN", "PENDING", "TRIGGER_PENDING"} and str(o.get("trantype") or "").upper() == "B":
                    oid = str(o.get("norenordno") or "")
                    if oid:
                        await self.client.cancel_order(oid)
                        cancelled_entries += 1
        except Exception as exc:
            logger.warning("/kill order book cancel error: %s", exc)

        # 3. Run reconciliation
        await self.reconciliation.reconcile(trigger="KILL")

        # 4. Exit TG_ open positions using double-exit lock
        exited = 0
        remaining_exposure: list[str] = []
        for pos in self.position_manager.list_open_positions():
            ltp = self.health.ltp_by_symbol.get(pos.symbol, pos.avg_entry_price)
            exit_prc = round_to_tick(max(0.05, ltp - self.config.sl_escalation_grace), 0.05)
            res = await self.position_manager.exit_position(
                symbol=pos.symbol,
                exit_limit_price=exit_prc,
                reason="KILL_COMMAND",
            )
            if res.executed and res.remaining_qty == 0:
                exited += 1
            elif res.remaining_qty > 0:
                remaining_exposure.append(f"{pos.symbol}:{res.remaining_qty}")

        # 5 & 6. Verify remaining exposure
        for pos in self.position_manager.list_open_positions():
            tag = f"{pos.symbol}:{pos.filled_qty}"
            if tag not in remaining_exposure:
                remaining_exposure.append(tag)

        exp_str = ", ".join(remaining_exposure) if remaining_exposure else "NONE"
        return (
            f"*KILL Executed (Process Alive, Entries Disabled)*\n"
            f"Cancelled TG_ pending entries: `{cancelled_entries}`\n"
            f"Exited TG_ positions: `{exited}`\n"
            f"Remaining TG_ exposure: `{exp_str}`"
        )
