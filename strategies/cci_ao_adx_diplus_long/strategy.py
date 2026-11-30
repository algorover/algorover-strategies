from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class CciAoAdxDiplusLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType

    initial_capital: float = 100000.0
    leverage: float = 1.0
    adx_min: PositiveFloat = 25.0
    di_plus_max: PositiveFloat = 10.0
    cci_max: float = 0.0
    ao_max: float = 0.0
    di_plus_exit_min: PositiveFloat = 25.0
    cci_period: PositiveInt = 20
    adx_smoothing: PositiveInt = 14
    di_length: PositiveInt = 14
    ao_fast_length: PositiveInt = 5
    ao_slow_length: PositiveInt = 34
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 90


class CciAoAdxDiplusLong(Strategy):
    """CCI, AO and ADX filtered long-only entries on weak +DI.

    FMZ index 4277 (Multi-indicator-Combination-Trading-Strategy.md). Long when ADX
    above 25, +DI below 10, CCI below 0 and AO below 0; close when +DI exceeds 25.
    Pine equity sizing mapped to ``notional_fraction``. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: CciAoAdxDiplusLongConfig) -> None:
        super().__init__(config)
        if config.ao_fast_length >= config.ao_slow_length:
            raise ValueError("ao_fast_length must be less than ao_slow_length")
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._cci_closes: deque[float] = deque(maxlen=int(config.cci_period))
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self._smoothed_tr = 0.0
        self._smoothed_plus_dm = 0.0
        self._smoothed_minus_dm = 0.0
        self._smoothed_adx = 0.0
        self._dmi_samples = 0
        self._ao_fast: deque[float] = deque(maxlen=int(config.ao_fast_length))
        self._ao_slow: deque[float] = deque(maxlen=int(config.ao_slow_length))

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
        buy, sell = self._advance(bar, trade=True)
        if self._has_pending():
            return
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        if sell and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
            is_long = False
        if buy and not is_long:
            self._enter(OrderSide.BUY, bar.close.as_double())

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        cci = self._update_cci(bar)
        adx_val, di_plus = self._update_dmi(bar)
        ao = self._update_ao(bar)
        if None in (cci, adx_val, di_plus, ao):
            return False, False
        buy = (
            adx_val > float(self.config.adx_min)
            and di_plus < float(self.config.di_plus_max)
            and cci < float(self.config.cci_max)
            and ao < float(self.config.ao_max)
        )
        sell = di_plus > float(self.config.di_plus_exit_min)
        return buy, sell

    def _update_cci(self, bar: Bar) -> float | None:
        close = bar.close.as_double()
        self._cci_closes.append(close)
        if len(self._cci_closes) < self._cci_closes.maxlen:
            return None
        mean = sum(self._cci_closes) / len(self._cci_closes)
        deviation = sum(abs(v - mean) for v in self._cci_closes) / len(self._cci_closes)
        return 0.0 if deviation == 0.0 else (close - mean) / (0.015 * deviation)

    def _update_dmi(self, bar: Bar) -> tuple[float | None, float | None]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        if self._prev_close is None:
            self._prev_high = high
            self._prev_low = low
            self._prev_close = close
            return None, None
        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_high = high
        self._prev_low = low
        self._prev_close = close
        period = int(self.config.di_length)
        adx_period = int(self.config.adx_smoothing)
        if self._dmi_samples < period:
            self._smoothed_tr += tr
            self._smoothed_plus_dm += plus_dm
            self._smoothed_minus_dm += minus_dm
            self._dmi_samples += 1
            if self._dmi_samples < period:
                return None, None
            self._smoothed_tr /= period
            self._smoothed_plus_dm /= period
            self._smoothed_minus_dm /= period
        else:
            self._smoothed_tr += tr - self._smoothed_tr / period
            self._smoothed_plus_dm += plus_dm - self._smoothed_plus_dm / period
            self._smoothed_minus_dm += minus_dm - self._smoothed_minus_dm / period
        if self._smoothed_tr == 0.0:
            return None, None
        di_plus = 100.0 * self._smoothed_plus_dm / self._smoothed_tr
        di_minus = 100.0 * self._smoothed_minus_dm / self._smoothed_tr
        di_sum = di_plus + di_minus
        dx = 0.0 if di_sum == 0.0 else 100.0 * abs(di_plus - di_minus) / di_sum
        if self._dmi_samples == period:
            self._smoothed_adx = dx
        else:
            self._smoothed_adx += (dx - self._smoothed_adx) / adx_period
        return self._smoothed_adx, di_plus

    def _update_ao(self, bar: Bar) -> float | None:
        hl2 = (bar.high.as_double() + bar.low.as_double()) / 2.0
        self._ao_fast.append(hl2)
        self._ao_slow.append(hl2)
        if len(self._ao_fast) < self._ao_fast.maxlen or len(self._ao_slow) < self._ao_slow.maxlen:
            return None
        fast_ma = sum(self._ao_fast) / len(self._ao_fast)
        slow_ma = sum(self._ao_slow) / len(self._ao_slow)
        return fast_ma - slow_ma

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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
                strategy_slug="cci-ao-adx-diplus-long", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="cci-ao-adx-diplus-long", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity
    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._cci_closes.clear()
        self._prev_high = self._prev_low = self._prev_close = None
        self._smoothed_tr = self._smoothed_plus_dm = self._smoothed_minus_dm = 0.0
        self._smoothed_adx = 0.0
        self._dmi_samples = 0
        self._ao_fast.clear()
        self._ao_slow.clear()

        return True
