from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "entry-band-fixed-risk-bracket-flip"


class _EntryBandSignals:
    """Open/close range band from Pine bars ``[3 .. entry_band_bars-1]``."""

    def __init__(self, entry_band_bars: int) -> None:
        self.entry_band_bars = entry_band_bars
        self._opens: deque[float] = deque(maxlen=entry_band_bars)
        self._closes: deque[float] = deque(maxlen=entry_band_bars)
        self.band_high: float | None = None
        self.band_low: float | None = None

    def update(self, open_: float, close: float) -> None:
        self._opens.append(open_)
        self._closes.append(close)
        if len(self._opens) < self.entry_band_bars:
            self.band_high = None
            self.band_low = None
            return
        highs: list[float] = []
        lows: list[float] = []
        opens = list(self._opens)
        closes = list(self._closes)
        for pine_offset in range(3, self.entry_band_bars):
            index = -(pine_offset + 1)
            highs.extend((opens[index], closes[index]))
            lows.extend((opens[index], closes[index]))
        self.band_high = max(highs)
        self.band_low = min(lows)

    def reset(self) -> None:
        self._opens.clear()
        self._closes.clear()
        self.band_high = None
        self.band_low = None


class EntryBandFixedRiskBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    entry_band_bars: PositiveInt = 17
    warmup_days: PositiveInt = 14
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EntryBandFixedRiskBracketFlip(Strategy):
    """Entry-band breakout flip with midpoint stop and band trail.

    FMZ index 5113 (Breakout-Band-Fixed-Stop-Loss-Strategy.md). Pine enters long
    when flat and ``close > entryBand_high``, short when ``close < entryBand_low``,
    with stop at band midpoint and trailing to ``entryBand_low`` / ``entryBand_high``.
    Source ``period: 10m`` unsupported on Binance → ``1-HOUR-LAST-EXTERNAL``;
    ``entry_band_bars`` rescaled ``round(100 * 10 / 60) = 17``.
    Changelog 2026-08-20: band uses Pine offsets ``[3 .. entry_band_bars-1]``
    excluding the current bar (REAL_BUG).

    Managed runtime contract: one position opened only when flat, sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. The existing band
    midpoint stop (set at entry, trailing to the band edge) is kept as the loss exit; a
    hit cancels orders and latches reduce-only closes until actually flat. A position
    found without a recorded stop (e.g. after a restart) is closed through the same
    latch because the entry-time band midpoint cannot be rebuilt.
    """

    def __init__(self, config: EntryBandFixedRiskBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.entry_band_bars < 4:
            raise ValueError("entry_band_bars must be at least 4")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._bands = _EntryBandSignals(int(config.entry_band_bars))
        self._stop_long: float | None = None
        self._stop_short: float | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        unprotected = (is_long and self._stop_long is None) or (
            is_short and self._stop_short is None
        )
        if self._exit_pending or unprotected:
            # No recorded stop (restart) or latched exit: close; no entry on this path.
            self._advance(bar, trade=False)
            self._run_exit_latch(in_position)
            return
        if self._has_pending():
            self._advance(bar, trade=False)
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        long_entry, short_entry = self._advance(bar, trade=True)

        if is_long and self._stop_long is not None and low <= self._stop_long:
            self._stop_long = None
            self._run_exit_latch(True)
            return
        if is_short and self._stop_short is not None and high >= self._stop_short:
            self._stop_short = None
            self._run_exit_latch(True)
            return

        if is_long and self._bands.band_low is not None and self._stop_long is not None:
            self._stop_long = max(self._stop_long, self._bands.band_low)
        if is_short and self._bands.band_high is not None and self._stop_short is not None:
            self._stop_short = min(self._stop_short, self._bands.band_high)

        if not in_position:
            self._stop_long = None
            self._stop_short = None
            band_high, band_low = self._bands.band_high, self._bands.band_low
            if band_high is None or band_low is None:
                return
            midpoint = (band_high + band_low) / 2.0
            if long_entry and self._enter(OrderSide.BUY, close):
                self._stop_long = midpoint
            elif short_entry and self._enter(OrderSide.SELL, close):
                self._stop_short = midpoint

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        self._bands.update(bar.open.as_double(), bar.close.as_double())
        if not trade or self._bands.band_high is None or self._bands.band_low is None:
            return False, False
        close = bar.close.as_double()
        long_entry = close > self._bands.band_high
        short_entry = close < self._bands.band_low
        return long_entry, short_entry

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _run_exit_latch(self, in_position: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def _qty(self, price: float) -> Quantity | None:
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._bands.reset()
        self._stop_long = None
        self._stop_short = None
        self._exit_pending = False
