from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

STRATEGY_SLUG = "mtf-ema-macd-atr-dynamic-size-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class MtfEmaMacdAtrDynamicSizeFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf_bar_spec: str = "8-HOUR-LAST-EXTERNAL"
    ema_fast_length: PositiveInt = 7
    ema_slow_length: PositiveInt = 90
    atr_length: PositiveInt = 14
    stop_atr_mult: PositiveFloat = 1.5
    take_atr_mult: PositiveFloat = 3.0
    volume_ma_length: PositiveInt = 50
    trend_strength_high: PositiveFloat = 2.0
    trend_strength_low: PositiveFloat = 0.5
    # Source tiers 0.70 / 0.30 / 0.50 of balance, expressed relative to the strong tier
    # (order_fraction) so the per-order fraction never exceeds order_fraction.
    weak_size_ratio: PositiveFloat = 0.3 / 0.7
    base_size_ratio: PositiveFloat = 0.5 / 0.7
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.7
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.84


class MtfEmaMacdAtrDynamicSizeFlip(Strategy):
    """EMA stack plus MACD cross with 8h volume filter and dynamic sizing.

    FMZ index 4308 (Multi-Timeframe-Trend-Following-Strategy-with-Dynamic-Position-Sizing-and-ATR-Based-Take-Profit-Stop-Loss-System.md).
    Long when price above fast EMA above slow EMA with MACD cross up and 8h close above
    8h EMA7 with volume above its SMA; short mirrored with the same 8h gate as Pine.
    Position size scales with EMA spread vs ATR; ATR bracket at entry (short bracket
    inverted because Pine reused long stop/limit variables). Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``; Pine ``480`` (8h) → ``8-HOUR-LAST-EXTERNAL``.

    Strategy Refactor V3: every opening goes through the shared capital-fraction decision
    with the Runtime exposure snapshot. ``order_fraction`` is the strong tier (source 0.70
    of balance); weak/base tiers are applied as a ``strategy_size_multiplier`` <= 1. An
    opposite signal closes reduce-only first and opens only in ``on_position_closed`` once
    flat with nothing pending. The ATR bracket (fixed at the signal close) exits through a
    persistent reduce-only latch; a position without bracket state (restart, unknown entry
    ATR) or without a strategy position record is closed through the same latch.
    """

    def __init__(self, config: MtfEmaMacdAtrDynamicSizeFlipConfig) -> None:
        super().__init__(config)
        for name in ("weak_size_ratio", "base_size_ratio"):
            if getattr(config, name) > 1.0:
                raise ValueError(f"{name} must be <= 1")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.htf_bar_type = BarType.from_str(f"{config.instrument_id}-{config.htf_bar_spec}")
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow_length))
        self._htf_ema_fast = ExponentialMovingAverage(int(config.ema_fast_length))
        self._htf_volume_ma = SimpleMovingAverage(int(config.volume_ma_length))
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._macd_fast = ExponentialMovingAverage(12)
        self._macd_slow = ExponentialMovingAverage(26)
        self._macd_signal = ExponentialMovingAverage(9)
        self._htf_close: float | None = None
        self._htf_volume: float | None = None
        self._prev_macd: float | None = None
        self._prev_signal: float | None = None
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
        self.request_bars(self.htf_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.htf_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.htf_bar_type:
            self._advance_htf(data)
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.htf_bar_type:
            self._advance_htf(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and (
            not self._has_position_record()
            or self._stop_price <= 0.0
            or self._bracket_hit(long=is_long, high=high, low=low)
        )

        state = self._advance(bar, trade=True)
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if self._has_pending() or state is None:
            return

        if state["long"] and not is_long:
            self._open_or_flip(OrderSide.BUY, close, state, flip=is_short)
        elif state["short"] and not is_short:
            self._open_or_flip(OrderSide.SELL, close, state, flip=is_long)

    def _open_or_flip(self, side: OrderSide, close: float, state: dict, *, flip: bool) -> None:
        entry = (side, close, float(state["atr"]), float(state["size_scale"]))
        if flip:
            # Close the opposite side first; open only once actually flat.
            self._deferred_entry = entry
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(*entry)

    def _open(self, side: OrderSide, close: float, atr_val: float, size_scale: float) -> None:
        self._set_brackets(close, atr_val, long=side == OrderSide.BUY)
        if not self._enter(side, close, size_scale):
            self._clear_brackets()

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._is_flat():
            self._clear_brackets()
        if self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(*entry)

    def _advance_htf(self, bar: Bar) -> None:
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        self._htf_close = close
        self._htf_volume = volume
        self._htf_ema_fast.update_raw(close)
        self._htf_volume_ma.update_raw(volume)

    def _htf_signal(self) -> bool:
        if self._htf_close is None or self._htf_volume is None:
            return False
        if not (self._htf_ema_fast.initialized and self._htf_volume_ma.initialized):
            return False
        return (
            self._htf_close > float(self._htf_ema_fast.value)
            and self._htf_volume > float(self._htf_volume_ma.value)
        )

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        self._atr.update_raw(high, low, close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)

        if not (
            self._ema_fast.initialized
            and self._ema_slow.initialized
            and self._atr.initialized
            and self._macd_fast.initialized
            and self._macd_slow.initialized
        ):
            return None

        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            return None

        signal_line = float(self._macd_signal.value)
        ema_fast = float(self._ema_fast.value)
        ema_slow = float(self._ema_slow.value)
        atr_val = float(self._atr.value)
        prev_macd = self._prev_macd
        prev_signal = self._prev_signal
        self._prev_macd = macd_line
        self._prev_signal = signal_line

        if not trade or prev_macd is None or prev_signal is None:
            return None

        h8_ok = self._htf_signal()
        macd_cross_up = _crossed_over(prev_macd, prev_signal, macd_line, signal_line)
        macd_cross_down = _crossed_under(prev_macd, prev_signal, macd_line, signal_line)
        long_cond = close > ema_fast and ema_fast > ema_slow and macd_cross_up and h8_ok
        short_cond = close < ema_fast and ema_fast < ema_slow and macd_cross_down and h8_ok

        trend_strength = (ema_fast - ema_slow) / (atr_val / close) if atr_val > 0.0 else 0.0
        if trend_strength > float(self.config.trend_strength_high):
            size_scale = 1.0
        elif trend_strength < float(self.config.trend_strength_low):
            size_scale = float(self.config.weak_size_ratio)
        else:
            size_scale = float(self.config.base_size_ratio)

        return {
            "long": long_cond,
            "short": short_cond,
            "atr": atr_val,
            "size_scale": size_scale,
        }

    def _set_brackets(self, close: float, atr_val: float, *, long: bool) -> None:
        stop_dist = atr_val * float(self.config.stop_atr_mult)
        take_dist = atr_val * float(self.config.take_atr_mult)
        if long:
            self._stop_price = close - stop_dist
            self._take_profit_price = close + take_dist
        else:
            self._stop_price = close + stop_dist
            self._take_profit_price = close - take_dist

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 and self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, size_scale: float = 1.0) -> bool:
        qty = self._qty(price, size_scale)
        if qty is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )
        return True

    def _has_position_record(self) -> bool:
        return bool(self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        ))

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self._clear_brackets()
        return False

    def _qty(self, price: float, size_scale: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price, contract_multiplier=float(self.instrument.multiplier),
                strategy_size_multiplier=size_scale,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(float(self.instrument.min_quantity)
                              if self.instrument.min_quantity is not None else None),
                min_notional=(float(self.instrument.min_notional)
                              if self.instrument.min_notional is not None else None),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.htf_bar_type)
