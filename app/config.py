"""Configuration loader, validation, and risk-based lot sizing for flattrade_bot."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from datetime import date, time
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv


class ConfigError(ValueError):
    """Raised when required configuration is missing or invalid."""


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None or value.strip() == "":
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise ConfigError(f"Invalid boolean value: {value!r}")


def _parse_int(value: str | None, default: int, name: str) -> int:
    if value is None or value.strip() == "":
        return default
    try:
        return int(value.strip())
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {value!r}") from exc


def _parse_float(value: str | None, default: float, name: str) -> float:
    if value is None or value.strip() == "":
        return default
    try:
        return float(value.strip())
    except ValueError as exc:
        raise ConfigError(f"{name} must be a float, got {value!r}") from exc


def _parse_time_hhmm(value: str | None, default: str, name: str) -> time:
    raw = (value or default).strip()
    parts = raw.split(":")
    if len(parts) != 2:
        raise ConfigError(f"{name} must be HH:MM (24h), got {raw!r}")
    try:
        hour, minute = int(parts[0]), int(parts[1])
        return time(hour=hour, minute=minute)
    except ValueError as exc:
        raise ConfigError(f"{name} has invalid time {raw!r}") from exc


def _parse_holidays(value: str | None) -> frozenset[date]:
    if not value or not value.strip():
        return frozenset()
    holidays: set[date] = set()
    for token in value.split(","):
        cleaned = token.strip()
        if not cleaned:
            continue
        try:
            holidays.add(date.fromisoformat(cleaned))
        except ValueError as exc:
            raise ConfigError(
                f"NSE_HOLIDAYS contains invalid ISO date {cleaned!r}"
            ) from exc
    return frozenset(holidays)


@dataclass(frozen=True, slots=True)
class LotSizingResult:
    """Breakdown of risk- and capital-constrained lot sizing."""

    lots: int
    qty: int
    lots_by_risk: int
    lots_by_capital: int
    risk_per_lot: float
    capital_required: float
    reason: str = "OK"


@dataclass(slots=True)
class Config:
    """Runtime configuration for flattrade_bot."""

    # Telegram Userbot (Telethon MTProto)
    telegram_api_id: int
    telegram_api_hash: str
    telegram_phone: str
    telegram_session_name: str
    signal_channel_id: int

    # Telegram Control Bot (@BotFather)
    control_bot_token: str
    admin_user_id: int

    # Broker & Multi-Bot Isolation
    shared_token_path: Path
    order_remarks: str
    paper_trade: bool
    allow_bfo: bool

    # Storage & Logging
    db_path: Path
    log_level: str

    # Capital, Risk & Sizing
    total_capital: float
    max_risk_per_trade: float
    max_lots_per_trade: int
    entry_slippage_buffer: float
    grace_points: float
    max_chase_pct: float
    max_daily_loss: float
    max_trades_per_day: int
    max_signal_age_sec: int

    # Execution & SL-LMT Escalation
    sl_trigger_buffer: float
    sl_fill_timeout_sec: float
    sl_escalation_grace: float

    # Session & Time Rules (IST)
    last_entry_time: time
    force_squareoff_time: time
    skip_expiry_after: time
    nse_holidays: frozenset[date] = field(default_factory=frozenset)

    # Stage 3 Risk, Capital & Execution Tuning
    max_capital_per_trade: float = 50000.0
    max_open_positions: int = 2
    websocket_stale_sec: float = 15.0
    unfilled_timeout_sec: float = 15.0
    trail_distance: float = 10.0

    def validate(self, *, require_secrets: bool = True) -> None:
        """Validate configuration invariants."""
        if require_secrets:
            if self.telegram_api_id <= 0:
                raise ConfigError("TELEGRAM_API_ID must be a positive integer")
            if not self.telegram_api_hash:
                raise ConfigError("TELEGRAM_API_HASH is required")
            if not self.telegram_phone:
                raise ConfigError("TELEGRAM_PHONE is required")
            if self.signal_channel_id == 0:
                raise ConfigError("SIGNAL_CHANNEL_ID is required")
            if not self.control_bot_token:
                raise ConfigError("CONTROL_BOT_TOKEN is required")
            if self.admin_user_id <= 0:
                raise ConfigError("ADMIN_USER_ID must be a positive integer")

        if not self.order_remarks:
            raise ConfigError("ORDER_REMARKS must not be empty")
        if self.total_capital <= 0:
            raise ConfigError("TOTAL_CAPITAL must be > 0")
        if self.max_risk_per_trade <= 0:
            raise ConfigError("MAX_RISK_PER_TRADE must be > 0")
        if self.max_lots_per_trade <= 0:
            raise ConfigError("MAX_LOTS_PER_TRADE must be > 0")
        if self.entry_slippage_buffer < 0:
            raise ConfigError("ENTRY_SLIPPAGE_BUFFER must be >= 0")
        if self.grace_points < 0:
            raise ConfigError("GRACE_POINTS must be >= 0")
        if self.max_chase_pct < 0:
            raise ConfigError("MAX_CHASE_PCT must be >= 0")
        if self.max_daily_loss <= 0:
            raise ConfigError("MAX_DAILY_LOSS must be > 0")
        if self.max_trades_per_day <= 0:
            raise ConfigError("MAX_TRADES_PER_DAY must be > 0")
        if self.max_signal_age_sec <= 0:
            raise ConfigError("MAX_SIGNAL_AGE_SEC must be > 0")
        if self.sl_trigger_buffer < 0:
            raise ConfigError("SL_TRIGGER_BUFFER must be >= 0")
        if self.sl_fill_timeout_sec <= 0:
            raise ConfigError("SL_FILL_TIMEOUT_SEC must be > 0")
        if self.sl_escalation_grace < 0:
            raise ConfigError("SL_ESCALATION_GRACE must be >= 0")
        if self.last_entry_time >= self.force_squareoff_time:
            raise ConfigError(
                "LAST_ENTRY_TIME must be earlier than FORCE_SQUAREOFF_TIME"
            )

    def is_nse_holiday(self, target_date: date) -> bool:
        """Return True if target_date is configured as an NSE holiday."""
        return target_date in self.nse_holidays


def load_config(
    env_path: Optional[str | Path] = None,
    *,
    require_secrets: bool = True,
) -> Config:
    """Load Config from environment variables (and optional .env file)."""
    if env_path is not None:
        load_dotenv(dotenv_path=Path(env_path), override=False)
    else:
        load_dotenv(override=False)

    cfg = Config(
        telegram_api_id=_parse_int(os.getenv("TELEGRAM_API_ID"), 0, "TELEGRAM_API_ID"),
        telegram_api_hash=os.getenv("TELEGRAM_API_HASH", "").strip(),
        telegram_phone=os.getenv("TELEGRAM_PHONE", "").strip(),
        telegram_session_name=os.getenv(
            "TELEGRAM_SESSION_NAME", "flattrade_userbot"
        ).strip(),
        signal_channel_id=_parse_int(
            os.getenv("SIGNAL_CHANNEL_ID"), 0, "SIGNAL_CHANNEL_ID"
        ),
        control_bot_token=os.getenv("CONTROL_BOT_TOKEN", "").strip(),
        admin_user_id=_parse_int(os.getenv("ADMIN_USER_ID"), 0, "ADMIN_USER_ID"),
        shared_token_path=Path(
            os.getenv("SHARED_TOKEN_PATH", "~/shared/token.json").strip()
        ).expanduser(),
        order_remarks=os.getenv("ORDER_REMARKS", "TG_BOT1").strip(),
        paper_trade=_parse_bool(os.getenv("PAPER_TRADE"), True),
        allow_bfo=_parse_bool(os.getenv("ALLOW_BFO"), False),
        db_path=Path(os.getenv("DB_PATH", "data/tradebot.db").strip()).expanduser(),
        log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper(),
        total_capital=_parse_float(
            os.getenv("TOTAL_CAPITAL"), 50000.0, "TOTAL_CAPITAL"
        ),
        max_risk_per_trade=_parse_float(
            os.getenv("MAX_RISK_PER_TRADE"), 1500.0, "MAX_RISK_PER_TRADE"
        ),
        max_lots_per_trade=_parse_int(
            os.getenv("MAX_LOTS_PER_TRADE"), 2, "MAX_LOTS_PER_TRADE"
        ),
        entry_slippage_buffer=_parse_float(
            os.getenv("ENTRY_SLIPPAGE_BUFFER"), 2.0, "ENTRY_SLIPPAGE_BUFFER"
        ),
        grace_points=_parse_float(os.getenv("GRACE_POINTS"), 0.0, "GRACE_POINTS"),
        max_chase_pct=_parse_float(
            os.getenv("MAX_CHASE_PCT"), 0.05, "MAX_CHASE_PCT"
        ),
        max_daily_loss=_parse_float(
            os.getenv("MAX_DAILY_LOSS"), 3000.0, "MAX_DAILY_LOSS"
        ),
        max_trades_per_day=_parse_int(
            os.getenv("MAX_TRADES_PER_DAY"), 5, "MAX_TRADES_PER_DAY"
        ),
        max_signal_age_sec=_parse_int(
            os.getenv("MAX_SIGNAL_AGE_SEC"), 30, "MAX_SIGNAL_AGE_SEC"
        ),
        sl_trigger_buffer=_parse_float(
            os.getenv("SL_TRIGGER_BUFFER"), 1.0, "SL_TRIGGER_BUFFER"
        ),
        sl_fill_timeout_sec=_parse_float(
            os.getenv("SL_FILL_TIMEOUT_SEC"), 3.0, "SL_FILL_TIMEOUT_SEC"
        ),
        sl_escalation_grace=_parse_float(
            os.getenv("SL_ESCALATION_GRACE"), 3.0, "SL_ESCALATION_GRACE"
        ),
        last_entry_time=_parse_time_hhmm(
            os.getenv("LAST_ENTRY_TIME"), "15:05", "LAST_ENTRY_TIME"
        ),
        force_squareoff_time=_parse_time_hhmm(
            os.getenv("FORCE_SQUAREOFF_TIME"), "15:20", "FORCE_SQUAREOFF_TIME"
        ),
        skip_expiry_after=_parse_time_hhmm(
            os.getenv("SKIP_EXPIRY_AFTER"), "14:30", "SKIP_EXPIRY_AFTER"
        ),
        nse_holidays=_parse_holidays(os.getenv("NSE_HOLIDAYS")),
        max_capital_per_trade=_parse_float(
            os.getenv("MAX_CAPITAL_PER_TRADE"),
            _parse_float(os.getenv("TOTAL_CAPITAL"), 50000.0, "TOTAL_CAPITAL"),
            "MAX_CAPITAL_PER_TRADE",
        ),
        max_open_positions=_parse_int(
            os.getenv("MAX_OPEN_POSITIONS"), 2, "MAX_OPEN_POSITIONS"
        ),
        websocket_stale_sec=_parse_float(
            os.getenv("WEBSOCKET_STALE_SEC"), 15.0, "WEBSOCKET_STALE_SEC"
        ),
        unfilled_timeout_sec=_parse_float(
            os.getenv("UNFILLED_TIMEOUT_SEC"), 15.0, "UNFILLED_TIMEOUT_SEC"
        ),
        trail_distance=_parse_float(
            os.getenv("TRAIL_DISTANCE"), 10.0, "TRAIL_DISTANCE"
        ),
    )
    cfg.validate(require_secrets=require_secrets)
    return cfg


def calculate_lot_size(
    *,
    max_risk_per_trade: float,
    available_capital: float,
    max_lots_per_trade: int,
    entry_high: float,
    channel_sl: float,
    entry_slippage_buffer: float,
    lot_size: int,
    buy_limit_price: float | None = None,
) -> LotSizingResult:
    """Compute risk-based and capital-capped lot count.

    Formula:
        lots_by_risk = floor(MAX_RISK_PER_TRADE / ((entry_high - channel_sl + ENTRY_SLIPPAGE_BUFFER) * lot_size))
        lots_by_capital = floor(available_capital / (limit_price * lot_size))
        final_lots = min(lots_by_risk, lots_by_capital, MAX_LOTS_PER_TRADE)
    """
    if lot_size <= 0:
        return LotSizingResult(0, 0, 0, 0, 0.0, 0.0, "Invalid lot_size <= 0")

    limit_price = buy_limit_price if buy_limit_price is not None else entry_high
    if limit_price <= 0:
        return LotSizingResult(0, 0, 0, 0, 0.0, 0.0, "Invalid limit_price <= 0")

    risk_points = entry_high - channel_sl + entry_slippage_buffer
    if risk_points <= 0:
        return LotSizingResult(
            0, 0, 0, 0, 0.0, 0.0, "Invalid risk_points <= 0 (SL >= entry_high)"
        )

    risk_per_lot = risk_points * lot_size
    lots_by_risk = math.floor(max_risk_per_trade / risk_per_lot)
    lots_by_capital = math.floor(max(0.0, available_capital) / (limit_price * lot_size))
    final_lots = max(0, min(lots_by_risk, lots_by_capital, max_lots_per_trade))

    if final_lots == 0:
        if lots_by_risk == 0:
            reason = "Risk per lot exceeds MAX_RISK_PER_TRADE"
        elif lots_by_capital == 0:
            reason = "Insufficient available capital for 1 lot"
        else:
            reason = "MAX_LOTS_PER_TRADE is 0"
    else:
        reason = "OK"

    return LotSizingResult(
        lots=final_lots,
        qty=final_lots * lot_size,
        lots_by_risk=lots_by_risk,
        lots_by_capital=lots_by_capital,
        risk_per_lot=round(risk_per_lot, 2),
        capital_required=round(final_lots * limit_price * lot_size, 2),
        reason=reason,
    )
