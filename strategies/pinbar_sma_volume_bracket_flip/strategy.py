from __future__ import annotations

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
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "pinbar-sma-volume-bracket-flip"


class PinbarSmaVolumeBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_length: PositiveInt = 50
    volume_avg_length: PositiveInt = 20
    wick_size: PositiveFloat = 0.6
    body_size: PositiveFloat = 0.3
    stop_body_mult: PositiveFloat = 2.0
    take_body_mult: PositiveFloat = 3.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class PinbarSmaVolumeBracketFlip(Strategy):
    """Trend-filtered pin bar reversal with volume gate and body brackets.

    FMZ index 5428 (Trend-Filtered-Pin-Bar-Reversal-Strategy.md). Bullish pin bar
    when lower wick dominates, small body, close above open and SMA50, volume above
    SMA20; bearish mirror below SMA50. Brackets at ``2× body`` stop and ``3× body``
    take from signal bar extremes. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A reversal closes the open
    position reduce-only first and opens only in ``on_position_closed`` once flat with
    no pending orders. The body-multiple stop fixed at entry is the loss exit; bracket
    exits cancel open orders and close reduce-only, latching until flat with nothing
    pending. An open position without bracket state (for example after a restart) is
    closed through the same latch because the signal-bar body stop cannot be rebuilt.

    Changelog 2026-08-21: initial port.
    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    bracket exit latch and restart protection.
    """

    def __init__(self, config: PinbarSmaVolumeBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_body_mult < 0.1:
            raise ValueError("stop_body_mult must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sma = SimpleMovingAverage(int(config.sma_length))
        self._volume_sma = SimpleMovingAverage(int(config.volume_avg_length))
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        bracket_hit = (
            in_position
            and not self._exit_pending
            and self._bracket_hit(high=high, low=low, is_long=is_long)
        )
        signals = self._advance(bar, trade=True)
        if self._exit_pending or bracket_hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if signals is None or self._has_pending():
            return
        bullish, bearish, stop_dist, take_dist, signal_low, signal_high = signals
        close = bar.close.as_double()

        if bullish and not is_long:
            entry = (OrderSide.BUY, close, signal_low - stop_dist, signal_high + take_dist)
        elif bearish and not is_short:
            entry = (OrderSide.SELL, close, signal_high + stop_dist, signal_low - take_dist)
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = entry
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(*entry)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(*entry)

    def _open(self, side: OrderSide, price: float, stop: float, take_profit: float) -> None:
        self._stop_price = stop
        self._take_profit_price = take_profit
        self._enter(side, price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool):
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        self._sma.update_raw(close)
        self._volume_sma.update_raw(volume)

        if not trade or not self._sma.initialized or not self._volume_sma.initialized:
            return None

        candle = high - low
        if candle <= 0.0:
            return None

        upper_wick = high - max(open_, close)
        lower_wick = min(open_, close) - low
        body = abs(close - open_)
        wick_ratio = float(self.config.wick_size)
        body_ratio = float(self.config.body_size)
        volume_threshold = self._volume_sma.value

        bullish = (
            lower_wick > wick_ratio * candle
            and body < body_ratio * candle
            and close > open_
            and close > self._sma.value
            and volume > volume_threshold
        )
        bearish = (
            upper_wick > wick_ratio * candle
            and body < body_ratio * candle
            and close < open_
            and close < self._sma.value
            and volume > volume_threshold
        )
        stop_dist = body * float(self.config.stop_body_mult)
        take_dist = body * float(self.config.take_body_mult)
        return bullish, bearish, stop_dist, take_dist, low, high

    def _bracket_hit(self, *, high: float, low: float, is_long: bool) -> bool:
        if self._stop_price <= 0.0:
            # Open position without bracket state (e.g. after a restart): exit, never hold
            # unprotected.
            return True
        if is_long:
            hit_stop = low <= self._stop_price
            hit_take = self._take_profit_price > 0.0 and high >= self._take_profit_price
            return hit_stop or hit_take
        hit_stop = high >= self._stop_price
        hit_take = self._take_profit_price > 0.0 and low <= self._take_profit_price
        return hit_stop or hit_take

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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

    def _qty(self, price: float):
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
