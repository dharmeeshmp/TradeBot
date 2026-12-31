"""2026 Flattrade transaction charges & net P&L calculators for Indian markets."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Segment(str, Enum):
    """Supported trading segments for charge calculation."""

    OPTIONS = "OPTIONS"
    FUTURES = "FUTURES"
    EQUITY_DELIVERY = "EQUITY_DELIVERY"
    EQUITY_INTRADAY = "EQUITY_INTRADAY"


@dataclass(frozen=True, slots=True)
class SegmentRates:
    """Fee schedule parameters for a market segment."""

    brokerage_flat: float
    stt_buy_rate: float
    stt_sell_rate: float
    exchange_txn_rate: float
    stamp_duty_buy_rate: float
    sebi_rate: float
    ipft_rate: float
    dp_sell_flat: float
    gst_rate: float = 0.18


# 2026 Flattrade (NSE) fee schedules
_SEGMENT_RATES: dict[Segment, SegmentRates] = {
    Segment.OPTIONS: SegmentRates(
        brokerage_flat=0.0,
        stt_buy_rate=0.0,
        stt_sell_rate=0.0015,       # 0.15% on sell-side premium turnover
        exchange_txn_rate=0.0003553, # 0.03553% NSE options txn charge
        stamp_duty_buy_rate=0.00003, # 0.003% on buy-side turnover
        sebi_rate=0.000001,          # Rs 10 / crore
        ipft_rate=0.000005,          # Rs 50 / crore (NSE options)
        dp_sell_flat=0.0,
    ),
    Segment.FUTURES: SegmentRates(
        brokerage_flat=0.0,
        stt_buy_rate=0.0,
        stt_sell_rate=0.0002,        # 0.02% on sell-side turnover
        exchange_txn_rate=0.0000173, # 0.00173% NSE futures txn charge
        stamp_duty_buy_rate=0.00002, # 0.002% on buy-side turnover
        sebi_rate=0.000001,          # Rs 10 / crore
        ipft_rate=0.000001,          # Rs 10 / crore
        dp_sell_flat=0.0,
    ),
    Segment.EQUITY_DELIVERY: SegmentRates(
        brokerage_flat=0.0,
        stt_buy_rate=0.001,          # 0.1% on buy turnover
        stt_sell_rate=0.001,         # 0.1% on sell turnover
        exchange_txn_rate=0.0000297, # 0.00297% NSE equity txn charge
        stamp_duty_buy_rate=0.00015, # 0.015% on buy turnover
        sebi_rate=0.000001,          # Rs 10 / crore
        ipft_rate=0.000001,          # Rs 10 / crore
        dp_sell_flat=20.0,           # Rs 20 + 18% GST on delivery sell
    ),
    Segment.EQUITY_INTRADAY: SegmentRates(
        brokerage_flat=0.0,
        stt_buy_rate=0.0,
        stt_sell_rate=0.00025,       # 0.025% on sell turnover
        exchange_txn_rate=0.0000297, # 0.00297% NSE equity txn charge
        stamp_duty_buy_rate=0.00003, # 0.003% on buy turnover
        sebi_rate=0.000001,          # Rs 10 / crore
        ipft_rate=0.000001,          # Rs 10 / crore
        dp_sell_flat=0.0,
    ),
}


@dataclass(frozen=True, slots=True)
class ChargesBreakdown:
    """Itemized regulatory & broker charges for a round-trip or single-leg trade."""

    segment: Segment
    buy_turnover: float
    sell_turnover: float
    total_turnover: float
    brokerage: float
    stt: float
    exchange_txn: float
    stamp_duty: float
    sebi_fee: float
    ipft_fee: float
    dp_charge: float
    gst: float
    total_charges: float
    gross_pnl: float
    net_pnl: float


def calculate_charges(
    segment: Segment,
    *,
    buy_price: float,
    sell_price: float,
    qty: int,
) -> ChargesBreakdown:
    """Calculate itemized 2026 Flattrade charges and net P&L for a closed trade."""
    if qty <= 0:
        raise ValueError("qty must be > 0")
    if buy_price < 0 or sell_price < 0:
        raise ValueError("buy_price and sell_price must be >= 0")

    rates = _SEGMENT_RATES[segment]
    buy_turnover = buy_price * qty
    sell_turnover = sell_price * qty
    total_turnover = buy_turnover + sell_turnover

    brokerage = rates.brokerage_flat
    # STT is rounded to nearest rupee per exchange convention on contract note,
    # while keeping exact float precision here or rounding to 2 decimals.
    stt = (buy_turnover * rates.stt_buy_rate) + (sell_turnover * rates.stt_sell_rate)
    exchange_txn = total_turnover * rates.exchange_txn_rate
    stamp_duty = buy_turnover * rates.stamp_duty_buy_rate
    sebi_fee = total_turnover * rates.sebi_rate
    ipft_fee = total_turnover * rates.ipft_rate
    dp_charge = rates.dp_sell_flat if sell_turnover > 0 else 0.0

    taxable_services = brokerage + exchange_txn + sebi_fee + ipft_fee + dp_charge
    gst = taxable_services * rates.gst_rate

    total_charges = (
        brokerage
        + stt
        + exchange_txn
        + stamp_duty
        + sebi_fee
        + ipft_fee
        + dp_charge
        + gst
    )
    gross_pnl = sell_turnover - buy_turnover
    net_pnl = gross_pnl - total_charges

    return ChargesBreakdown(
        segment=segment,
        buy_turnover=round(buy_turnover, 2),
        sell_turnover=round(sell_turnover, 2),
        total_turnover=round(total_turnover, 2),
        brokerage=round(brokerage, 2),
        stt=round(stt, 2),
        exchange_txn=round(exchange_txn, 2),
        stamp_duty=round(stamp_duty, 2),
        sebi_fee=round(sebi_fee, 4),
        ipft_fee=round(ipft_fee, 4),
        dp_charge=round(dp_charge, 2),
        gst=round(gst, 2),
        total_charges=round(total_charges, 2),
        gross_pnl=round(gross_pnl, 2),
        net_pnl=round(net_pnl, 2),
    )


def calculate_options_charges(
    buy_price: float, sell_price: float, qty: int
) -> ChargesBreakdown:
    """2026 Flattrade NSE Options charge calculator."""
    return calculate_charges(
        Segment.OPTIONS, buy_price=buy_price, sell_price=sell_price, qty=qty
    )


def calculate_futures_charges(
    buy_price: float, sell_price: float, qty: int
) -> ChargesBreakdown:
    """2026 Flattrade NSE Futures charge calculator."""
    return calculate_charges(
        Segment.FUTURES, buy_price=buy_price, sell_price=sell_price, qty=qty
    )


def calculate_equity_delivery_charges(
    buy_price: float, sell_price: float, qty: int
) -> ChargesBreakdown:
    """2026 Flattrade NSE Equity Delivery charge calculator."""
    return calculate_charges(
        Segment.EQUITY_DELIVERY, buy_price=buy_price, sell_price=sell_price, qty=qty
    )


def calculate_equity_intraday_charges(
    buy_price: float, sell_price: float, qty: int
) -> ChargesBreakdown:
    """2026 Flattrade NSE Equity Intraday charge calculator."""
    return calculate_charges(
        Segment.EQUITY_INTRADAY, buy_price=buy_price, sell_price=sell_price, qty=qty
    )
