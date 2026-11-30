from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, SimpleMovingAverage, Stochastics
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection


class AcStochDivergenceBracketFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ac_smooth_length: PositiveInt = 5
    ao_fast_length: PositiveInt = 5
    ao_slow_length: PositiveInt = 34
    stoch_k_length: PositiveInt = 14
    stoch_d_length: PositiveInt = 3
    divergence_lookback: PositiveInt = 5
    take_profit_pct: PositiveFloat = 0.2
    stop_loss_pct: PositiveFloat = 0.4
    max_hold_bars: PositiveInt = 20
    warmup_days: PositiveInt = 60


class AcStochDivergenceBracketFlip(Strategy):
    """AC and stochastic divergence entries with percent brackets.

    FMZ index 3720 (增强型动量震荡与随机背离量化交易策略-Enhanced-Momentum-Oscillator-and-Stochastic-Divergence-Quantitative-Trading-Strategy.md).
    Bullish divergence: new 5-bar price low vs prior window while AC rises and stochastic
    shows matching bullish divergence; bearish symmetric. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. Pine absolute ``tp_pips``/``sl_pips`` (0.0020/0.0040) converted
    to ``take_profit_pct``/``stop_loss_pct`` 0.2/0.4 preserving the 1:2 distance ratio.

    Changelog 2026-08-17: initial port.
    """

    def __init__(self, config: AcStochDivergenceBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        lb = int(config.divergence_lookback)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._mid_fast = SimpleMovingAverage(int(config.ao_fast_length))
        self._mid_slow = SimpleMovingAverage(int(config.ao_slow_length))
        self._ao_smooth = SimpleMovingAverage(int(config.ac_smooth_length))
        self._stoch = Stochastics(
            int(config.stoch_k_length),
            int(config.stoch_d_length),
            1,
            ma_type=MovingAverageType.SIMPLE,
            d_method="moving_average",
        )
        self._closes: deque[float] = deque(maxlen=lb + 1)
        self._ks: deque[float] = deque(maxlen=lb + 1)
        self._ac_values: deque[float] = deque(maxlen=2)
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._hold_bars = 0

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

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long or is_short:
            self._hold_bars += 1
            if self._hold_bars >= int(self.config.max_hold_bars):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()
                self._hold_bars = 0
                return

        if (is_long or is_short) and self._bracket_hit(high, low, is_long=is_long):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_brackets()
            self._hold_bars = 0
            is_long = is_short = False

        long_sig, short_sig = self._advance(bar, trade=True)
        if self._has_pending() or (not long_sig and not short_sig):
            return

        tp = float(self.config.take_profit_pct) / 100.0
        sl = float(self.config.stop_loss_pct) / 100.0
        if long_sig and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._stop_price = close * (1.0 - sl)
            self._take_profit_price = close * (1.0 + tp)
            self._enter(OrderSide.BUY, close)
            self._hold_bars = 0
        elif short_sig and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._stop_price = close * (1.0 + sl)
            self._take_profit_price = close * (1.0 - tp)
            self._enter(OrderSide.SELL, close)
            self._hold_bars = 0

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        mid = (high + low) / 2.0

        self._mid_fast.update_raw(mid)
        self._mid_slow.update_raw(mid)
        ao = None
        if self._mid_fast.initialized and self._mid_slow.initialized:
            ao = float(self._mid_fast.value) - float(self._mid_slow.value)
            self._ao_smooth.update_raw(ao)
        ac = None
        if ao is not None and self._ao_smooth.initialized:
            ac = ao - float(self._ao_smooth.value)

        self._stoch.update_raw(high, low, close)

        prev_ac = self._ac_values[-1] if self._ac_values else None
        if ac is not None:
            self._ac_values.append(ac)

        prev_closes = list(self._closes)
        prev_ks = list(self._ks)
        self._closes.append(close)
        k_val = float(self._stoch.value_k) if self._stoch.initialized else None
        if k_val is not None:
            self._ks.append(k_val)

        lb = int(self.config.divergence_lookback)
        long_sig = short_sig = False
        if (
            trade
            and ac is not None
            and prev_ac is not None
            and len(prev_closes) >= lb
            and len(self._closes) >= lb
            and len(prev_ks) >= lb
            and len(self._ks) >= lb
        ):
            curr_low = min(list(self._closes)[-lb:])
            prev_low = min(prev_closes[-lb:])
            curr_high = max(list(self._closes)[-lb:])
            prev_high = max(prev_closes[-lb:])
            curr_k_low = min(list(self._ks)[-lb:])
            prev_k_low = min(prev_ks[-lb:])
            curr_k_high = max(list(self._ks)[-lb:])
            prev_k_high = max(prev_ks[-lb:])

            stoch_bull = curr_low < prev_low and curr_k_low > prev_k_low
            stoch_bear = curr_high > prev_high and curr_k_high < prev_k_high
            long_sig = curr_low < prev_low and ac > prev_ac and stoch_bull
            short_sig = curr_high > prev_high and ac < prev_ac and stoch_bear

        return long_sig, short_sig

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if is_long:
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
        current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
        assert self.instrument is not None
        try:
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                price=price, contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(
                quantity=quantity.as_double(), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None),
                min_notional=(self.instrument.min_notional.as_double() if self.instrument.min_notional else None),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="ac-stoch-divergence-bracket-flip", error=exc,
                instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug="ac-stoch-divergence-bracket-flip", instrument_id=str(self.config.instrument_id),
            context={"initial_capital": decision.initial_capital, "leverage": decision.leverage,
                     "order_fraction": decision.order_fraction, "target_notional": decision.target_notional,
                     "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._mid_fast.reset()
        self._mid_slow.reset()
        self._ao_smooth.reset()
        self._stoch.reset()
        self._closes.clear()
        self._ks.clear()
        self._ac_values.clear()
        self._clear_brackets()
        self._hold_bars = 0
