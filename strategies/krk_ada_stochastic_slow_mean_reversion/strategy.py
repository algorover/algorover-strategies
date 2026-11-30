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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "krk-ada-stochastic-slow-mean-reversion"


class KrkAdaStochasticSlowMeanReversionConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration matching the numeric defaults in the FMZ source."""

    instrument_id: InstrumentId
    bar_type: BarType
    stochastic_period: PositiveInt = 26
    overbought_level: PositiveFloat = 81.0
    oversold_level: PositiveFloat = 20.0
    smooth_k: PositiveInt = 3
    smooth_d: PositiveInt = 3
    min_k_value: PositiveFloat = 11.0
    sma_period: PositiveInt = 200
    rsi_period: PositiveInt = 14
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 10
    fill_stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.001
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0012


class KrkAdaStochasticSlowMeanReversion(Strategy):
    """Trade the two independent entry paths from the FMZ strategy.

    Slow Stochastic crosses can enter without the trend or RSI conditions.
    The additional close/SMA cross path uses RSI as its dummy AI signal and
    is the only path that installs the source's ten-percent protective stop.
    Opposite entries reverse the net position, while same-side entries are
    ignored to match Pine's default pyramiding setting.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot (legacy fixed 100 USDT order cash =
    ``initial_capital x leverage x order_fraction``). An opposite entry closes the open
    position reduce-only first and defers the new entry until ``on_position_closed``
    proves the account flat with no pending orders. The added ``fill_stop_loss_pct``
    loss exit (not in the source) protects every position from the actual average
    entry price on completed bars, alongside the source stop of the protected path.
    Stop exits latch (cancel open orders, keep closing reduce-only) until actually flat
    with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, fill_stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: KrkAdaStochasticSlowMeanReversionConfig) -> None:
        super().__init__(config)
        if config.overbought_level > 100.0 or config.oversold_level > 100.0:
            raise ValueError("Stochastic thresholds must be <= 100")
        if config.min_k_value > 100.0:
            raise ValueError("min_k_value must be <= 100")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        if not 0.1 <= config.fill_stop_loss_pct < 100.0:
            raise ValueError("fill_stop_loss_pct must be in [0.1, 100)")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")

        self.instrument: Instrument | None = None
        self._closes: deque[float] = deque(maxlen=config.sma_period + 1)
        self._highs: deque[float] = deque(maxlen=config.stochastic_period)
        self._lows: deque[float] = deque(maxlen=config.stochastic_period)
        self._raw_stochastic: deque[float] = deque(maxlen=config.smooth_k)
        self._k_values: deque[float] = deque(maxlen=config.smooth_d + 1)
        self._previous_close: float | None = None
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        self._rsi: float | None = None
        self._stop_price: float | None = None
        self._stop_direction = 0
        self._exit_pending = False
        self._deferred_entry: tuple[int, bool, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, trade: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        if trade:
            # A deferred reversal entry belongs to the bar that produced it only.
            self._deferred_entry = None
            if self._risk_exit(high=high, low=low):
                self._update_indicators(high=high, low=low, close=close)
                return

        previous_close = self._previous_close
        previous_sma = self._current_sma()
        previous_k = self._k_values[-1] if self._k_values else None
        previous_d = self._current_d()
        self._update_indicators(high=high, low=low, close=close)
        current_sma = self._current_sma()
        current_k = self._k_values[-1] if self._k_values else None
        current_d = self._current_d()

        if not trade or self._has_pending():
            return
        signal = self._entry_signal(
            previous_close=previous_close,
            current_close=close,
            previous_sma=previous_sma,
            current_sma=current_sma,
            previous_k=previous_k,
            previous_d=previous_d,
            current_k=current_k,
            current_d=current_d,
            rsi=self._rsi,
        )
        if signal != (0, False):
            self._apply_signal(direction=signal[0], protected=signal[1], price=close)

    def _update_indicators(self, *, high: float, low: float, close: float) -> None:
        prior_close = self._previous_close
        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)
        self._previous_close = close

        if len(self._highs) == self.config.stochastic_period:
            lowest = min(self._lows)
            highest = max(self._highs)
            raw = 0.0 if highest == lowest else 100.0 * (close - lowest) / (highest - lowest)
            self._raw_stochastic.append(raw)
            if len(self._raw_stochastic) == self.config.smooth_k:
                self._k_values.append(sum(self._raw_stochastic) / self.config.smooth_k)

        if prior_close is None:
            return
        change = close - prior_close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._average_gain is None or self._average_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self.config.rsi_period:
                return
            self._average_gain = sum(self._seed_gains) / self.config.rsi_period
            self._average_loss = sum(self._seed_losses) / self.config.rsi_period
        else:
            period = self.config.rsi_period
            self._average_gain = (self._average_gain * (period - 1) + gain) / period
            self._average_loss = (self._average_loss * (period - 1) + loss) / period

        if self._average_loss == 0.0:
            self._rsi = 100.0 if self._average_gain > 0.0 else 50.0
        else:
            ratio = self._average_gain / self._average_loss
            self._rsi = 100.0 - 100.0 / (1.0 + ratio)

    def _current_sma(self) -> float | None:
        if len(self._closes) < self.config.sma_period:
            return None
        values = list(self._closes)[-self.config.sma_period :]
        return sum(values) / self.config.sma_period

    def _current_d(self) -> float | None:
        if len(self._k_values) < self.config.smooth_d:
            return None
        values = list(self._k_values)[-self.config.smooth_d :]
        return sum(values) / self.config.smooth_d

    def _entry_signal(
        self,
        *,
        previous_close: float | None,
        current_close: float,
        previous_sma: float | None,
        current_sma: float | None,
        previous_k: float | None,
        previous_d: float | None,
        current_k: float | None,
        current_d: float | None,
        rsi: float | None,
    ) -> tuple[int, bool]:
        """Return ``(direction, protected)`` in the FMZ execution order."""
        if None in (previous_k, previous_d, current_k, current_d):
            return (0, False)
        assert previous_k is not None
        assert previous_d is not None
        assert current_k is not None
        assert current_d is not None
        cross_up = previous_k <= previous_d and current_k > current_d
        cross_down = previous_k >= previous_d and current_k < current_d

        if cross_up and self.config.min_k_value < current_k < self.config.oversold_level:
            return (1, False)
        if cross_down and current_k > self.config.overbought_level and current_k > self.config.min_k_value:
            return (-1, False)

        if previous_close is None or previous_sma is None or current_sma is None or rsi is None:
            return (0, False)
        close_cross_up = previous_close <= previous_sma and current_close > current_sma
        close_cross_down = previous_close >= previous_sma and current_close < current_sma
        if (
            close_cross_up
            and self.config.min_k_value < current_k < self.config.oversold_level
            and rsi > 50.0
        ):
            return (1, True)
        if (
            close_cross_down
            and current_k > self.config.overbought_level
            and current_k > self.config.min_k_value
            and rsi < 50.0
        ):
            return (-1, True)
        return (0, False)

    def _stop_triggered(self, *, high: float, low: float) -> bool:
        if self._stop_price is None:
            return False
        if self._stop_direction > 0:
            return self.portfolio.is_net_long(self.config.instrument_id) and low <= self._stop_price
        return self.portfolio.is_net_short(self.config.instrument_id) and high >= self._stop_price

    def _fill_stop_hit(self, *, high: float, low: float, is_long: bool) -> bool:
        """Percent stop from the actual average fill; restart-safe (read from cache)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.fill_stop_loss_pct)
        # Compare scaled by 100 so an exact touch of the percent level is not missed.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _risk_exit(self, *, high: float, low: float) -> bool:
        """Run the source and fill stops; return True while an exit is in progress."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and (
            self._stop_triggered(high=high, low=low)
            or self._fill_stop_hit(high=high, low=low, is_long=is_long)
        )
        if not (self._exit_pending or stop_hit):
            return False
        self._stop_price = None
        self._stop_direction = 0
        return self._latch_exit(in_position)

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _apply_signal(self, *, direction: int, protected: bool, price: float) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (direction > 0 and is_long) or (direction < 0 and is_short):
            return
        if is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (direction, protected, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(direction=direction, protected=protected, price=price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        direction, protected, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(direction=direction, protected=protected, price=price)

    def _enter(self, *, direction: int, protected: bool, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        side = OrderSide.BUY if direction > 0 else OrderSide.SELL
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        )
        self._stop_direction = direction if protected else 0
        if protected:
            stop_fraction = self.config.stop_loss_pct / 100.0
            self._stop_price = price * (1.0 - stop_fraction if direction > 0 else 1.0 + stop_fraction)
        else:
            self._stop_price = None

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._raw_stochastic.clear()
        self._k_values.clear()
        self._previous_close = None
        self._average_gain = None
        self._average_loss = None
        self._seed_gains.clear()
        self._seed_losses.clear()
        self._rsi = None
        self._stop_price = None
        self._stop_direction = 0
        self._exit_pending = False
        self._deferred_entry = None
