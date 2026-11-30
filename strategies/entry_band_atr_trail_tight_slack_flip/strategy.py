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
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "entry-band-atr-trail-tight-slack-flip"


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


class EntryBandAtrTrailTightSlackFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    entry_band_bars: PositiveInt = 100
    sl_atr_length: PositiveInt = 24
    sl_atr_mult_tight: PositiveFloat = 1.5
    sl_atr_mult_slack: PositiveFloat = 4.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class EntryBandAtrTrailTightSlackFlip(Strategy):
    """Entry-band breakout with ATR trailing stop tight-to-slack.

    FMZ index 5214 (Adaptive-ATR-Trailing-Stop-Loss-Strategy.md). Pine enters
    long/short on band break when flat; ``strategy.exit`` stop trails with
    1.5×ATR when flat-side reference and ratchets ``max/min`` with 4×ATR slack
    while in position. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    Review 2026-08-20: track open side via portfolio, not a local flag set before fill.

    Managed runtime contract: one position opened only when flat, sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. The existing
    ratcheting ATR trail (anchored at the entry bar's tight stop) is kept as the loss
    exit; a hit cancels orders and latches reduce-only closes until actually flat. A
    position found without an anchored trail (e.g. after a restart) has it rebuilt at
    the average fill -/+ tight x ATR, or is closed when ATR is not ready.
    """

    def __init__(self, config: EntryBandAtrTrailTightSlackFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.sl_atr_mult_tight < 0.1 or config.sl_atr_mult_slack < 0.1:
            raise ValueError("ATR stop multipliers must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._bands = _EntryBandSignals(int(config.entry_band_bars))
        self._atr = AverageTrueRange(int(config.sl_atr_length))
        self._trail_long: float | None = None
        self._trail_short: float | None = None
        self._trail_anchored = False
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

    def _position_sides(self) -> tuple[bool, bool]:
        if self.portfolio is None:
            return False, False
        return (
            self.portfolio.is_net_long(self.config.instrument_id),
            self.portfolio.is_net_short(self.config.instrument_id),
        )

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        is_long, is_short = self._position_sides()
        in_position = is_long or is_short
        if not self._exit_pending and in_position and not self._trail_anchored:
            self._rebuild_trail(long=is_long)
        if self._exit_pending:
            # No entry on the exit path, even once the latch releases.
            self._advance(bar, trade=False)
            self._run_exit_latch(in_position)
            return
        if self._has_pending():
            self._advance(bar, trade=False)
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        long_entry, short_entry = self._advance(bar, trade=True)

        if is_long and self._trail_long is not None and low <= self._trail_long:
            self._trail_long = None
            self._run_exit_latch(True)
            return
        if is_short and self._trail_short is not None and high >= self._trail_short:
            self._trail_short = None
            self._run_exit_latch(True)
            return

        if not in_position:
            self._trail_anchored = False
            if long_entry:
                self._enter(OrderSide.BUY, close)
            elif short_entry:
                self._enter(OrderSide.SELL, close)

    def _rebuild_trail(self, *, long: bool) -> None:
        """Restart without an anchored trail: rebuild it from the average fill and ATR."""
        average = self._average_fill()
        if average is None or not self._atr.initialized:
            self._exit_pending = True
            return
        tight = float(self.config.sl_atr_mult_tight) * float(self._atr.value)
        if long:
            self._trail_long = average - tight
        else:
            self._trail_short = average + tight
        self._trail_anchored = True

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        open_ = bar.open.as_double()
        close = bar.close.as_double()
        self._bands.update(open_, close)
        self._atr.update_raw(
            bar.high.as_double(),
            bar.low.as_double(),
            close,
        )
        if not self._atr.initialized:
            return False, False

        atr = float(self._atr.value)
        tight = float(self.config.sl_atr_mult_tight) * atr
        slack = float(self.config.sl_atr_mult_slack) * atr
        body_low = min(open_, close)
        body_high = max(open_, close)
        tight_bull = body_low - tight
        tight_bear = body_high + tight
        slack_bull = body_low - slack
        slack_bear = body_high + slack

        is_long, is_short = self._position_sides()
        if is_long:
            prior = self._trail_long if self._trail_long is not None else slack_bull
            self._trail_long = max(prior, slack_bull)
        else:
            self._trail_long = tight_bull
        if is_short:
            prior = self._trail_short if self._trail_short is not None else slack_bear
            self._trail_short = min(prior, slack_bear)
        else:
            self._trail_short = tight_bear

        if (
            not trade
            or self._bands.band_high is None
            or self._bands.band_low is None
        ):
            return False, False
        long_entry = close > self._bands.band_high
        short_entry = close < self._bands.band_low
        return long_entry, short_entry

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_fill(self) -> float | None:
        for position in self._open_positions():
            average = float(position.avg_px_open)
            if average > 0.0:
                return average
        return None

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
            self._trail_anchored = False

    def on_position_closed(self, event) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False
            self._trail_anchored = False

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        # The trail set from this entry bar (tight stop) is the anchored stop.
        self._trail_anchored = True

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
        self._atr.reset()
        self._trail_long = None
        self._trail_short = None
        self._trail_anchored = False
        self._exit_pending = False
