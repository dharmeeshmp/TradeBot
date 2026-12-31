"""Telegram signal parser for NIFTY/SENSEX options with ad/milestone filtering."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Optional


class SignalAction(str, Enum):
    """Structured parser output actions."""

    BUY = "BUY"
    EXIT = "EXIT"
    IGNORE = "IGNORE"
    REJECT = "REJECT"


class ProductType(str, Enum):
    """Instrument-independent product type (mapped to broker codes in broker/client.py)."""

    INTRADAY = "INTRADAY"
    DELIVERY = "DELIVERY"


ALLOWED_INDICES = frozenset({"NIFTY", "SENSEX"})
IGNORED_INDICES = frozenset({"BANKNIFTY", "FINNIFTY", "MIDCPNIFTY"})

_PROMO_URL_TOKENS = ("HTTPS://", "HTTP://", "T.ME/")
_PROMO_WORD_RE = re.compile(
    r"\b(?:JOIN|VIP|PREMIUM|DISCOUNT|OFFER|FREE\s+TRIAL|WEBINAR|REGISTER|WHATSAPP)\b",
    re.IGNORECASE,
)
_MILESTONE_RE = re.compile(r"\b\d+(?:\.\d+)?\s*\+{2,}")

# Example: "BUY NIFTY PE 25600" or "BUY SENSEX CE 80500"
_BUY_HEADER_RE = re.compile(
    r"\bBUY\s+(?P<index>[A-Z]+)\s+(?P<opt_type>CE|PE)\s+(?P<strike>\d{4,6})\b",
    re.IGNORECASE,
)

# Example: "Entry Range: ₹100 - ₹105", "Entry: 100 to 105", "100 - 105"
_ENTRY_RANGE_RE = re.compile(
    r"(?:ENTRY(?:\s+RANGE)?\s*[:\-]?\s*)?"
    r"(?:₹|RS\.?\s*)?(?P<low>\d+(?:\.\d+)?)\s*(?:-|TO)\s*(?:₹|RS\.?\s*)?(?P<high>\d+(?:\.\d+)?)",
    re.IGNORECASE,
)

# Example: "Stop Loss: ₹85", "SL: 85", "Stop Loss 85.5"
_SL_RE = re.compile(
    r"\b(?:STOP\s*LOSS|SL)\s*[:\-]?\s*(?:₹|RS\.?\s*)?(?P<sl>\d+(?:\.\d+)?)",
    re.IGNORECASE,
)

# Example: "Target: ₹130", "TGT: 130 / 150"
_TARGET_RE = re.compile(
    r"\b(?:TARGET|TGT)\s*[:\-]?\s*(?:₹|RS\.?\s*)?(?P<target>\d+(?:\.\d+)?)",
    re.IGNORECASE,
)

_EXIT_PHRASE_RE = re.compile(
    r"\b(?:BOOK\s+PROFITS?|BOOK\s+LOSS|SL\s+HIT|EXIT|CLOSE|SQUARE\s*OFF|COST\s+TO\s+COST)\b",
    re.IGNORECASE,
)

_UPDATE_ON_INDEX_RE = re.compile(
    r"\bUPDATE\s+ON\s+(?P<index>[A-Z]+)\b(?:\s+(?P<opt_type>CE|PE)\s+(?P<strike>\d{4,6}))?",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ParsedSignal:
    """Structured result from parsing a Telegram channel message."""

    action: SignalAction
    reason: str
    index_name: Optional[str] = None
    option_type: Optional[str] = None
    strike: Optional[int] = None
    entry_low: Optional[float] = None
    entry_high: Optional[float] = None
    stop_loss: Optional[float] = None
    target: Optional[float] = None
    product: ProductType = ProductType.INTRADAY
    reply_to_msg_id: Optional[int] = None


def _is_promo_or_milestone(text: str) -> Optional[str]:
    upper = text.upper()
    for token in _PROMO_URL_TOKENS:
        if token in upper:
            return f"Filtered promotional link ({token})"
    if match := _PROMO_WORD_RE.search(text):
        return f"Filtered promotional keyword ({match.group(0).upper()})"
    if match := _MILESTONE_RE.search(text):
        return f"Filtered milestone hype ({match.group(0)})"
    return None


def _detect_product(text: str) -> ProductType:
    upper = text.upper()
    if any(k in upper for k in ("CARRY FORWARD", "CARRYFORWARD", "BTST", "NRML", "OVERNIGHT", "POSITIONAL")):
        return ProductType.DELIVERY
    return ProductType.INTRADAY


def parse_signal(
    text: str,
    *,
    is_edited: bool = False,
    reply_to_msg_id: Optional[int] = None,
) -> ParsedSignal:
    """Parse a raw Telegram signal into BUY, EXIT, IGNORE, or REJECT."""
    cleaned = (text or "").strip()
    if not cleaned:
        return ParsedSignal(action=SignalAction.IGNORE, reason="Empty message")

    if is_edited:
        return ParsedSignal(
            action=SignalAction.REJECT,
            reason="Edited signal rejected",
            reply_to_msg_id=reply_to_msg_id,
        )

    # 1. Ad & milestone filtering MUST run before BUY/EXIT regex
    if filter_reason := _is_promo_or_milestone(cleaned):
        return ParsedSignal(
            action=SignalAction.IGNORE,
            reason=filter_reason,
            reply_to_msg_id=reply_to_msg_id,
        )

    # 2. Check BUY format
    if buy_match := _BUY_HEADER_RE.search(cleaned):
        index_name = buy_match.group("index").upper()
        option_type = buy_match.group("opt_type").upper()
        strike = int(buy_match.group("strike"))

        if index_name in IGNORED_INDICES or index_name not in ALLOWED_INDICES:
            return ParsedSignal(
                action=SignalAction.IGNORE,
                reason=f"Unsupported or non-option index: {index_name}",
                index_name=index_name,
                option_type=option_type,
                strike=strike,
            )

        # Strip the header before searching for entry range / SL so strike isn't confused
        body = cleaned[buy_match.end():]
        entry_match = _ENTRY_RANGE_RE.search(body)
        if not entry_match:
            return ParsedSignal(
                action=SignalAction.REJECT,
                reason="BUY signal missing entry range",
                index_name=index_name,
                option_type=option_type,
                strike=strike,
            )

        entry_low = float(entry_match.group("low"))
        entry_high = float(entry_match.group("high"))
        if entry_low <= 0 or entry_high <= 0 or entry_high < entry_low:
            return ParsedSignal(
                action=SignalAction.REJECT,
                reason=f"Ambiguous/invalid entry range: {entry_low} - {entry_high}",
                index_name=index_name,
                option_type=option_type,
                strike=strike,
                entry_low=entry_low,
                entry_high=entry_high,
            )

        sl_match = _SL_RE.search(body)
        if not sl_match:
            return ParsedSignal(
                action=SignalAction.REJECT,
                reason="BUY signal missing Stop Loss",
                index_name=index_name,
                option_type=option_type,
                strike=strike,
                entry_low=entry_low,
                entry_high=entry_high,
            )

        stop_loss = float(sl_match.group("sl"))
        if stop_loss <= 0 or stop_loss >= entry_high:
            return ParsedSignal(
                action=SignalAction.REJECT,
                reason=f"Invalid Stop Loss ({stop_loss}) vs entry_high ({entry_high})",
                index_name=index_name,
                option_type=option_type,
                strike=strike,
                entry_low=entry_low,
                entry_high=entry_high,
                stop_loss=stop_loss,
            )

        target_match = _TARGET_RE.search(body)
        target = float(target_match.group("target")) if target_match else None

        return ParsedSignal(
            action=SignalAction.BUY,
            reason="Valid BUY signal",
            index_name=index_name,
            option_type=option_type,
            strike=strike,
            entry_low=entry_low,
            entry_high=entry_high,
            stop_loss=stop_loss,
            target=target,
            product=_detect_product(cleaned),
            reply_to_msg_id=reply_to_msg_id,
        )

    # 3. Check EXIT format: exit phrase + ("Update on NIFTY/SENSEX ..." OR reply_to_msg_id)
    if _EXIT_PHRASE_RE.search(cleaned):
        update_match = _UPDATE_ON_INDEX_RE.search(cleaned)
        if update_match:
            idx = update_match.group("index").upper()
            if idx not in ALLOWED_INDICES:
                return ParsedSignal(
                    action=SignalAction.IGNORE,
                    reason=f"Exit update for ignored index: {idx}",
                    index_name=idx,
                    reply_to_msg_id=reply_to_msg_id,
                )
            opt_type = update_match.group("opt_type")
            strike_str = update_match.group("strike")
            return ParsedSignal(
                action=SignalAction.EXIT,
                reason="Exit signal via Update header",
                index_name=idx,
                option_type=opt_type.upper() if opt_type else None,
                strike=int(strike_str) if strike_str else None,
                reply_to_msg_id=reply_to_msg_id,
            )

        if reply_to_msg_id is not None:
            return ParsedSignal(
                action=SignalAction.EXIT,
                reason="Exit signal via reply_to_msg_id",
                reply_to_msg_id=reply_to_msg_id,
            )

        return ParsedSignal(
            action=SignalAction.IGNORE,
            reason="Exit phrase without 'Update on NIFTY/SENSEX' or reply_to_msg_id",
        )

    return ParsedSignal(action=SignalAction.IGNORE, reason="Unrecognized message format")


def compute_max_buy_limit(
    entry_high: float,
    grace_points: float,
    max_chase_pct: float,
) -> float:
    """Compute entry limit ceiling: min(entry_high + GRACE_POINTS, entry_high * (1 + MAX_CHASE_PCT))."""
    return round(
        min(entry_high + grace_points, entry_high * (1.0 + max_chase_pct)),
        2,
    )


def validate_entry_ltp(
    ltp: float,
    entry_low: float,
    max_buy_limit: float,
) -> tuple[bool, str]:
    """Validate live LTP against lower-bound sanity (0.80 * entry_low) and max_buy_limit."""
    if ltp <= 0:
        return False, f"Invalid LTP {ltp}"
    lower_bound = entry_low * 0.80
    if ltp < lower_bound:
        return False, f"LTP {ltp} below 80% sanity floor ({lower_bound:.2f})"
    if ltp > max_buy_limit:
        return False, f"LTP {ltp} exceeds max_buy_limit ({max_buy_limit:.2f})"
    return True, "OK"
