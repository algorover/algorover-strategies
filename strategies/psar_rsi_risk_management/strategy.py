from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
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


STRATEGY_SLUG = "psar-rsi-risk-management"


class _Rsi:
    """Calculate Pine-compatible RSI with Wilder smoothing after an SMA seed."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._previous_close: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        self._average_gain = 0.0
        self._average_loss = 0.0
        self.value = 0.0
        self.initialized = False

    def update(self, close: float) -> None:
        if self._previous_close is None:
            self._previous_close = close
            return

        change = close - self._previous_close
        self._previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)

        if not self.initialized:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self.period:
                return
            self._average_gain = sum(self._seed_gains) / self.period
            self._average_loss = sum(self._seed_losses) / self.period
            self.initialized = True
        else:
            weight = self.period - 1
            self._average_gain = (self._average_gain * weight + gain) / self.period
            self._average_loss = (self._average_loss * weight + loss) / self.period

        if self._average_loss == 0.0:
            self.value = 100.0 if self._average_gain > 0.0 else 0.0
        elif self._average_gain == 0.0:
            self.value = 0.0
        else:
            relative_strength = self._average_gain / self._average_loss
            self.value = 100.0 - 100.0 / (1.0 + relative_strength)

    def reset(self) -> None:
        self._previous_close = None
        self._seed_gains.clear()
        self._seed_losses.clear()
        self._average_gain = 0.0
        self._average_loss = 0.0
        self.value = 0.0
        self.initialized = False


class _Psar:
    """Calculate Pine-style Parabolic SAR from completed OHLC bars."""

    def __init__(self, start: float, increment: float, maximum: float) -> None:
        self.start = start
        self.increment = increment
        self.maximum = maximum
        self.uptrend = True
        self.extreme = 0.0
        self.acceleration = start
        self.value = 0.0
        self._next_value = 0.0
        self._bar_index = -1
        self.initialized = False

    def update(
        self,
        *,
        high: float,
        low: float,
        close: float,
        previous_high: float | None,
        previous_low: float | None,
        previous_close: float | None,
        second_previous_high: float | None,
        second_previous_low: float | None,
    ) -> None:
        self._bar_index += 1
        if self._bar_index == 0:
            return
        assert previous_high is not None
        assert previous_low is not None
        assert previous_close is not None

        if self._bar_index == 1:
            if close > previous_close:
                self.uptrend = True
                self.extreme = high
                previous_sar = previous_low
                previous_extreme = high
            else:
                self.uptrend = False
                self.extreme = low
                previous_sar = previous_high
                previous_extreme = low
            self.value = previous_sar + self.start * (previous_extreme - previous_sar)
            self.initialized = True
        else:
            self.value = self._next_value
            reversed_trend = False
            if self.uptrend and self.value > low:
                reversed_trend = True
                self.uptrend = False
                self.value = max(self.extreme, high)
                self.extreme = low
                self.acceleration = self.start
            elif not self.uptrend and self.value < high:
                reversed_trend = True
                self.uptrend = True
                self.value = min(self.extreme, low)
                self.extreme = high
                self.acceleration = self.start

            if not reversed_trend:
                if self.uptrend and high > self.extreme:
                    self.extreme = high
                    self.acceleration = min(
                        self.acceleration + self.increment,
                        self.maximum,
                    )
                elif not self.uptrend and low < self.extreme:
                    self.extreme = low
                    self.acceleration = min(
                        self.acceleration + self.increment,
                        self.maximum,
                    )

            if self.uptrend:
                self.value = min(self.value, previous_low)
                if second_previous_low is not None:
                    self.value = min(self.value, second_previous_low)
            else:
                self.value = max(self.value, previous_high)
                if second_previous_high is not None:
                    self.value = max(self.value, second_previous_high)

        self._next_value = self.value + self.acceleration * (self.extreme - self.value)

    def reset(self) -> None:
        self.uptrend = True
        self.extreme = 0.0
        self.acceleration = self.start
        self.value = 0.0
        self._next_value = 0.0
        self._bar_index = -1
        self.initialized = False


def _cross_signals(
    *,
    previous_close: float,
    close: float,
    previous_psar: float,
    psar: float,
    rsi: float,
    overbought: float,
    oversold: float,
) -> tuple[bool, bool]:
    """Return the long-entry and long-exit signals for one completed bar."""
    crossed_above = previous_close <= previous_psar and close > psar
    crossed_below = previous_close >= previous_psar and close < psar
    return crossed_above and rsi < oversold, crossed_below and rsi > overbought


class PsarRsiRiskManagementConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    psar_start: PositiveFloat = 0.02
    psar_increment: PositiveFloat = 0.02
    psar_maximum: PositiveFloat = 0.2
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    take_profit_pct: PositiveFloat = 5.0
    stop_loss_pct: PositiveFloat = 3.0
    warmup_days: PositiveInt = 7
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class PsarRsiRiskManagement(Strategy):
    """Long-only PSAR crossover strategy confirmed by RSI extremes.

    The strategy ports FMZ 483528 without adding filters. A long entry requires
    close to cross above PSAR while RSI is below the oversold threshold. A cross
    below PSAR while RSI is above the overbought threshold closes the long.
    Fixed take-profit and stop-loss levels are anchored to the signal-bar close.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot. The source bracket is
    kept; after a restart it is rebuilt from the actual average entry, and a net
    position without a strategy position record is closed. Bracket exits latch until
    flat with nothing pending.
    """

    def __init__(self, config: PsarRsiRiskManagementConfig) -> None:
        super().__init__(config)
        if config.psar_start > config.psar_maximum:
            raise ValueError("psar_start must be <= psar_maximum")
        if config.psar_increment > config.psar_maximum:
            raise ValueError("psar_increment must be <= psar_maximum")
        if config.rsi_oversold >= config.rsi_overbought:
            raise ValueError("rsi_oversold must be below rsi_overbought")
        if config.rsi_overbought > 100.0:
            raise ValueError("rsi_overbought must be <= 100")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = _Rsi(int(config.rsi_length))
        self._psar = _Psar(
            float(config.psar_start),
            float(config.psar_increment),
            float(config.psar_maximum),
        )
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._previous_close: float | None = None
        self._second_previous_high: float | None = None
        self._second_previous_low: float | None = None
        self._previous_psar: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        signals = self._advance(bar, trade=True)
        if self._exit_pending or risk_hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = False

        if signals is None or self._has_pending():
            return
        buy_signal, sell_signal = signals
        close = bar.close.as_double()
        if buy_signal and not is_long:
            if self._enter(OrderSide.BUY, close):
                self._set_brackets(close)
        elif sell_signal and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_brackets()

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prior_psar = self._previous_psar

        self._psar.update(
            high=high,
            low=low,
            close=close,
            previous_high=self._previous_high,
            previous_low=self._previous_low,
            previous_close=self._previous_close,
            second_previous_high=self._second_previous_high,
            second_previous_low=self._second_previous_low,
        )
        self._rsi.update(close)

        previous_close = self._previous_close
        self._second_previous_high = self._previous_high
        self._second_previous_low = self._previous_low
        self._previous_high = high
        self._previous_low = low
        self._previous_close = close
        self._previous_psar = self._psar.value if self._psar.initialized else None

        if (
            not trade
            or not self._rsi.initialized
            or not self._psar.initialized
            or previous_close is None
            or prior_psar is None
        ):
            return (False, False) if not trade else None
        return _cross_signals(
            previous_close=previous_close,
            close=close,
            previous_psar=prior_psar,
            psar=self._psar.value,
            rsi=self._rsi.value,
            overbought=float(self.config.rsi_overbought),
            oversold=float(self.config.rsi_oversold),
        )

    def _set_brackets(self, entry: float) -> None:
        self._take_profit_price = entry * (
            1.0 + float(self.config.take_profit_pct) / 100.0
        )
        self._stop_price = entry * (1.0 - float(self.config.stop_loss_pct) / 100.0)

    def _bracket_hit(self, *, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        return low <= self._stop_price or high >= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or not is_long:
            # A net position without a strategy position record (or a short this
            # long-only strategy never opens): exit rather than hold unprotected.
            return True
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            # Restart without bracket state: rebuild the source bracket from the actual fill.
            entry = float(positions[0].avg_px_open)
            if entry <= 0.0:
                return True
            self._set_brackets(entry)
        return self._bracket_hit(high=high, low=low)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._quantity(price)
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

    def _quantity(self, price: float):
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._rsi.reset()
        self._psar.reset()
        self._previous_high = None
        self._previous_low = None
        self._previous_close = None
        self._second_previous_high = None
        self._second_previous_low = None
        self._previous_psar = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
