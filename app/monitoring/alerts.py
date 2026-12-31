"""Formatted Telegram alerts exclusively to ADMIN_USER_ID (zero secrets leaked)."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable, Optional

import requests

from app.config import Config

logger = logging.getLogger(__name__)


class TelegramAlerter:
    """Non-blocking Telegram Bot API alerter locked to ADMIN_USER_ID."""

    def __init__(
        self,
        config: Config,
        *,
        post_fn: Callable[..., Any] = requests.post,
    ) -> None:
        self.config = config
        self._post_fn = post_fn

    async def send_message(self, text: str) -> bool:
        """Send a Markdown message to ADMIN_USER_ID; never raises on network failure."""
        token = self.config.control_bot_token
        admin_id = self.config.admin_user_id
        if not token or admin_id <= 0:
            logger.debug("Telegram alert skipped (missing token/admin_id): %s", text)
            return False

        url = f"https://api.telegram.org/bot{token}/sendMessage"
        payload = {
            "chat_id": admin_id,
            "text": text,
            "parse_mode": "Markdown",
            "disable_web_page_preview": True,
        }
        try:
            resp = await asyncio.to_thread(
                self._post_fn, url, json=payload, timeout=10
            )
            if not getattr(resp, "ok", False):
                logger.warning("Telegram sendMessage returned HTTP %s", getattr(resp, "status_code", "?"))
                return False
            return True
        except Exception as exc:
            logger.warning("Telegram sendMessage failed: %s", exc)
            return False

    async def send_bot_online(
        self,
        *,
        paper_trade: bool,
        safe_mode: bool,
        total_capital: float,
        grace_points: float,
    ) -> bool:
        mode = "PAPER" if paper_trade else "LIVE"
        status = "SAFE_MODE" if safe_mode else "READY"
        msg = (
            f"*flattrade_bot Online* (`{mode}` | `{status}`)\n"
            f"Capital: `Rs {total_capital:,.2f}` | Grace: `{grace_points:.2f}` pts\n"
            f"Remarks: `{self.config.order_remarks}`"
        )
        return await self.send_message(msg)

    async def send_order_placed(
        self,
        *,
        tsym: str,
        prd: str,
        qty: int,
        lots: int,
        entry_price: float,
        cap_limit: float,
        sl_price: float,
        target_price: Optional[float],
        capital_used: float,
    ) -> bool:
        tgt_str = f"`Rs {target_price:.2f}`" if target_price is not None else "`None`"
        msg = (
            f"*Order Filled:* `{tsym}` (`{prd}`)\n"
            f"Qty: `{qty}` ({lots} lot(s))\n"
            f"Entry: `Rs {entry_price:.2f}` (Cap: `Rs {cap_limit:.2f}`)\n"
            f"SL-LMT: `Rs {sl_price:.2f}` | Target: {tgt_str}\n"
            f"Capital Used: `Rs {capital_used:,.2f}`\n"
            f"Quick Edit: `/setsl {sl_price:.2f}` | `/settarget <price>`"
        )
        return await self.send_message(msg)

    async def send_partial_fill(
        self, *, tsym: str, filled_qty: int, ordered_qty: int, avg_price: float
    ) -> bool:
        msg = (
            f"*Partial Fill:* `{tsym}`\n"
            f"Filled `{filled_qty}/{ordered_qty}` @ `Rs {avg_price:.2f}`\n"
            f"SL-LMT sized to `{filled_qty}`."
        )
        return await self.send_message(msg)

    async def send_sl_event(self, *, tsym: str, event: str, details: str) -> bool:
        msg = f"*SL Event ({event}):* `{tsym}`\n{details}"
        return await self.send_message(msg)

    async def send_pnl_receipt(
        self,
        *,
        tsym: str,
        qty: int,
        entry_price: float,
        exit_price: float,
        gross_pnl: float,
        charges: float,
        net_pnl: float,
        reason: str,
    ) -> bool:
        msg = (
            f"*Trade Closed:* `{tsym}` (`{reason}`)\n"
            f"Qty: `{qty}` | Entry: `Rs {entry_price:.2f}` -> Exit: `Rs {exit_price:.2f}`\n"
            f"Gross P&L: `Rs {gross_pnl:,.2f}` | Charges: `Rs {charges:,.2f}`\n"
            f"*Net P&L:* `Rs {net_pnl:,.2f}`"
        )
        return await self.send_message(msg)
