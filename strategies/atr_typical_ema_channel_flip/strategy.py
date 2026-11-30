from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class AtrTypicalEmaChannelFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_period: PositiveInt = 10
    atr_period: PositiveInt = 10
    track_ratio: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 7.0
    warmup_days: PositiveInt = 45


class AtrTypicalEmaChannelFlip(Strategy):
    """ATR channel break on typical-price EMA midline with midline/stop exits.

    FMZ index 4684 (数字货币期货多品种ATR策略教学.md). Mylanguage breaks above
    ``UPBAND`` / below ``DOWNBAND`` with midline take-profit and percent stop;
    JS port uses ``TA.ATR`` bands on ``EMA((H+L+C)/3)`` with the same cross
    entries and midline or ``stopLoss`` fraction exits. Multi-symbol template
    omitted — single-instrument bar logic only. Source ``period: 1d`` /
    ``86400`` → ``1-DAY-LAST-EXTERNAL``. ``openRatio`` sizing mapped to
    ``notional_fraction`` 0.30.

    Changelog:
    - 2026-08-19: entry/exit use bar -2/-1 cross and prior-bar exit like FMZ
      ``收盘价模型``; ``stop_loss_pct`` 7.0 with ``/ 100`` (was 0.07 fraction).
    """

    def __init__(self, config: AtrTypicalEmaChannelFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._mid_ema = ExponentialMovingAverage(int(config.ema_period))
        self._atr = AverageTrueRange(int(config.atr_period), ma_type=MovingAverageType.WILDER)
        self._prev_close: float | None = None
        self._prev_mid: float | None = None
        self._prev_up: float | None = None
        self._prev_down: float | None = None
        self._prev2_close: float | None = None
        self._prev2_up: float | None = None
        self._prev2_down: float | None = None
        self._entry_price: float | None = None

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
        levels = self._advance(bar, trade=True)
        if levels is None or self._has_pending():
            return

        signal_close = levels["signal_close"]
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        long_entry = levels["long_entry"]
        short_entry = levels["short_entry"]

        if long_entry:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                is_short = False
            if not is_long:
                self._enter(OrderSide.BUY, signal_close)
                self._entry_price = signal_close
        elif short_entry:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                is_long = False
            if not is_short:
                self._enter(OrderSide.SELL, signal_close)
                self._entry_price = signal_close
        else:
            stop_frac = float(self.config.stop_loss_pct) / 100.0
            exit_close = levels["exit_close"]
            exit_mid = levels["exit_mid"]
            if is_long and self._entry_price is not None and exit_close is not None and exit_mid is not None:
                if exit_close <= exit_mid or exit_close <= self._entry_price * (1.0 - stop_frac):
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    self._entry_price = None
            elif is_short and self._entry_price is not None and exit_close is not None and exit_mid is not None:
                if exit_close >= exit_mid or exit_close >= self._entry_price * (1.0 + stop_frac):
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    self._entry_price = None

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        hlc3 = (high + low + close) / 3.0
        self._mid_ema.update_raw(hlc3)
        self._atr.handle_bar(bar)

        if not self._mid_ema.initialized or not self._atr.initialized:
            return None

        mid = float(self._mid_ema.value)
        atr = float(self._atr.value)
        track = float(self.config.track_ratio)
        up = mid + track * atr
        down = mid - track * atr

        prev_close = self._prev_close
        prev_mid = self._prev_mid
        prev_up = self._prev_up
        prev_down = self._prev_down
        prev2_close = self._prev2_close
        prev2_up = self._prev2_up
        prev2_down = self._prev2_down

        long_entry = short_entry = False
        if (
            trade
            and prev2_close is not None
            and prev_close is not None
            and prev2_up is not None
            and prev_up is not None
            and prev2_down is not None
            and prev_down is not None
        ):
            long_entry = _crossed_over(prev2_close, prev2_up, prev_close, prev_up)
            short_entry = _crossed_under(prev2_close, prev2_down, prev_close, prev_down)

        self._prev2_close = prev_close
        self._prev2_up = prev_up
        self._prev2_down = prev_down
        self._prev_close = close
        self._prev_mid = mid
        self._prev_up = up
        self._prev_down = down

        if not trade:
            return None
        return {
            "signal_close": prev_close if prev_close is not None else close,
            "exit_close": prev_close,
            "exit_mid": prev_mid,
            "long_entry": long_entry,
            "short_entry": short_entry,
        }

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
        assert self.instrument is not None
        if price <= 0.0:
            return None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), max_equivalent_leverage=self.config.max_equivalent_leverage, price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            validate_order_minimums(quantity=float(quantity), price=price, contract_multiplier=float(self.instrument.multiplier))
            emit_order_sizing_approved(strategy_slug=self.__class__.__name__, context={"price": price, "quantity": float(quantity), "current_equity": equity, "current_gross_exposure": gross, "reserved_open_order_exposure": reserved})
            return quantity
        except (OrderSizingError, ValueError) as error:
            if isinstance(error, OrderSizingError): emit_order_sizing_rejection(strategy_slug=self.__class__.__name__, error=error, context={"price": price})
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
