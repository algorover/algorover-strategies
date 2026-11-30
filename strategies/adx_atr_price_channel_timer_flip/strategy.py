from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class PineRma:
    def __init__(self, period: int) -> None:
        self.period = period
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, raw: float | None) -> float | None:
        if raw is None:
            return self.value
        if self.value is None:
            self._seed.append(raw)
            if len(self._seed) < self.period:
                return None
            self.value = sum(self._seed) / self.period
            self._seed.clear()
            return self.value
        self.value = (self.value * (self.period - 1) + raw) / self.period
        return self.value


class AdxAtrPriceChannelTimerFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 20
    exit_length: PositiveInt = 10
    atr_multiplier: PositiveFloat = 3.2
    adx_threshold: PositiveFloat = 25.0
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 30


class AdxAtrPriceChannelTimerFlip(Strategy):
    """ADX-regime adaptive price channel entries with timed exit.

    FMZ index 5220 (自适应价格通道策略Adaptive-Price-Channel-Strategy.md).
    Sideways (ADX<25): channel breakout both sides. Trending: long above upper
    channel when +DI>-DI; short below lower when +DI<-DI. Exit after
    ``exit_length`` bars in position (Pine counter bug corrected). Source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. Date window omitted.
    """

    def __init__(self, config: AdxAtrPriceChannelTimerFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        lb = int(config.length)
        self._highs: deque[float] = deque(maxlen=lb)
        self._lows: deque[float] = deque(maxlen=lb)
        self._tr_rma = PineRma(lb)
        self._plus_dm_rma = PineRma(lb)
        self._minus_dm_rma = PineRma(lb)
        self._adx_rma = PineRma(lb)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._bars_in_position = 0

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
        values = self._advance(bar, trade=True)
        if values is None:
            return

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long or is_short:
            self._bars_in_position += 1
            if self._bars_in_position >= int(self.config.exit_length):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._bars_in_position = 0
                return

        if self._has_pending():
            return

        hh, ll, atr, plus_di, minus_di, adx = values
        upper = hh - float(self.config.atr_multiplier) * atr
        lower = ll + float(self.config.atr_multiplier) * atr
        threshold = float(self.config.adx_threshold)

        long_sig = short_sig = False
        if adx < threshold:
            long_sig = close > upper
            short_sig = close < lower
        elif plus_di > minus_di:
            long_sig = close > upper
        elif plus_di < minus_di:
            short_sig = close < lower

        if long_sig and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
            self._bars_in_position = 0
        elif short_sig and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)
            self._bars_in_position = 0

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[float, float, float, float, float, float] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)

        if self._prev_high is None:
            tr = high - low
            plus_dm = minus_dm = None
        else:
            tr = max(high - low, abs(high - self._prev_high), abs(low - self._prev_low))  # type: ignore[arg-type]
            up_move = high - self._prev_high  # type: ignore[operator]
            down_move = self._prev_low - low  # type: ignore[operator]
            plus_dm = up_move if up_move > down_move and up_move > 0.0 else 0.0
            minus_dm = down_move if down_move > up_move and down_move > 0.0 else 0.0
        self._prev_high = high
        self._prev_low = low

        tr_smooth = self._tr_rma.update(tr)
        plus_smooth = self._plus_dm_rma.update(plus_dm)
        minus_smooth = self._minus_dm_rma.update(minus_dm)
        if (
            tr_smooth in {None, 0.0}
            or plus_smooth is None
            or minus_smooth is None
            or len(self._highs) < int(self.config.length)
        ):
            return None

        plus_di = 100.0 * plus_smooth / tr_smooth
        minus_di = 100.0 * minus_smooth / tr_smooth
        denom = plus_di + minus_di if plus_di + minus_di != 0.0 else 1.0
        dx = 100.0 * abs(plus_di - minus_di) / denom
        adx = self._adx_rma.update(dx)
        if adx is None:
            return None
        if not trade:
            return None
        return max(self._highs), min(self._lows), tr_smooth, plus_di, minus_di, adx

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), price=price, contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved,
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="adx-atr-price-channel-timer-flip", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="adx-atr-price-channel-timer-flip", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._tr_rma = PineRma(int(self.config.length))
        self._plus_dm_rma = PineRma(int(self.config.length))
        self._minus_dm_rma = PineRma(int(self.config.length))
        self._adx_rma = PineRma(int(self.config.length))
        self._prev_high = None
        self._prev_low = None
        self._bars_in_position = 0
