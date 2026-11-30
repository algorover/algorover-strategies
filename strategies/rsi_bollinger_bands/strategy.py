from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-bollinger-bands"


class RsiBollingerBandsConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the representable FMZ inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 9
    rsi_oversold: PositiveFloat = 30.0
    rsi_overbought: PositiveFloat = 69.0
    bb_length: PositiveInt = 60
    bb_multiplier: PositiveFloat = 2.0
    warmup_days: PositiveInt = 4
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class _PineRsi:
    """Wilder RSI state seeded with the first simple average of changes."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._previous: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self.value: float | None = None

    def update(self, value: float) -> None:
        if self._previous is None:
            self._previous = value
            return

        change = value - self._previous
        self._previous = value
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._average_gain is None or self._average_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self.period:
                return
            self._average_gain = sum(self._seed_gains) / self.period
            self._average_loss = sum(self._seed_losses) / self.period
        else:
            weight = self.period - 1
            self._average_gain = (self._average_gain * weight + gain) / self.period
            self._average_loss = (self._average_loss * weight + loss) / self.period

        self.value = self._calculate(self._average_gain, self._average_loss)

    @staticmethod
    def _calculate(average_gain: float, average_loss: float) -> float | None:
        if average_gain == 0.0 and average_loss == 0.0:
            return None
        if average_loss == 0.0:
            return 100.0
        relative_strength = average_gain / average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)

    def reset(self) -> None:
        self._previous = None
        self._seed_gains.clear()
        self._seed_losses.clear()
        self._average_gain = None
        self._average_loss = None
        self.value = None


class _RollingBollinger:
    """Population-standard-deviation Bollinger Bands over one price source."""

    def __init__(self, period: int, multiplier: float) -> None:
        self.period = period
        self.multiplier = multiplier
        self._values: deque[float] = deque(maxlen=period)
        self.middle: float | None = None
        self.upper: float | None = None
        self.lower: float | None = None

    @property
    def initialized(self) -> bool:
        return len(self._values) == self.period

    def update(self, value: float) -> None:
        self._values.append(value)
        if not self.initialized:
            return
        middle = sum(self._values) / self.period
        variance = sum((item - middle) ** 2 for item in self._values) / self.period
        deviation = self.multiplier * sqrt(variance)
        self.middle = middle
        self.upper = middle + deviation
        self.lower = middle - deviation

    def reset(self) -> None:
        self._values.clear()
        self.middle = None
        self.upper = None
        self.lower = None


class RsiBollingerBands(Strategy):
    """Reverse a net position when synchronized RSI and band crosses occur.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the fixed ``trade_size``
    of one unit). The close-first reversal is kept; the reversal entry opens only once flat
    with nothing pending. The source has no loss exit, so ``stop_loss_pct`` closes when a
    completed bar breaches that distance from the actual average entry (also after a
    restart); a net position without a strategy position record is closed. Risk exits latch
    until flat with nothing pending and drop any pending reversal.
    """

    def __init__(self, config: RsiBollingerBandsConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.rsi = _PineRsi(config.rsi_length)
        self.bollinger = _RollingBollinger(config.bb_length, config.bb_multiplier)
        self._previous_close: float | None = None
        self._previous_rsi: float | None = None
        self._previous_upper: float | None = None
        self._previous_lower: float | None = None
        self._pending_reversal: OrderSide | None = None
        self._exit_pending = False
        self._latest_price: float | None = None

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
            self._update_and_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        signal = self._update_and_signal(bar)
        self._latest_price = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signal is None:
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        if (is_long and signal == OrderSide.SELL) or (is_short and signal == OrderSide.BUY):
            self._pending_reversal = signal
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if not is_long and not is_short:
            self._enter(signal, self._latest_price)

    def on_position_closed(self, event) -> None:
        """Submit the opposite entry only after the prior net position closes."""
        if self._pending_reversal is None:
            return
        side = self._pending_reversal
        self._pending_reversal = None
        if self._exit_pending or self._latest_price is None:
            return
        if not self._is_flat() or self._has_pending():
            return
        self._enter(side, self._latest_price)

    def _update_and_signal(self, bar: Bar) -> OrderSide | None:
        """Update open-based indicators and test close against current bands."""
        current_open = bar.open.as_double()
        current_close = bar.close.as_double()
        self.rsi.update(current_open)
        self.bollinger.update(current_open)
        current_rsi = self.rsi.value
        current_upper = self.bollinger.upper
        current_lower = self.bollinger.lower

        signal = self._signal(
            previous_close=self._previous_close,
            current_close=current_close,
            previous_rsi=self._previous_rsi,
            current_rsi=current_rsi,
            previous_upper=self._previous_upper,
            current_upper=current_upper,
            previous_lower=self._previous_lower,
            current_lower=current_lower,
            oversold=self.config.rsi_oversold,
            overbought=self.config.rsi_overbought,
        )
        self._previous_close = current_close
        self._previous_rsi = current_rsi
        self._previous_upper = current_upper
        self._previous_lower = current_lower
        return signal

    @staticmethod
    def _signal(
        *,
        previous_close: float | None,
        current_close: float,
        previous_rsi: float | None,
        current_rsi: float | None,
        previous_upper: float | None,
        current_upper: float | None,
        previous_lower: float | None,
        current_lower: float | None,
        oversold: float,
        overbought: float,
    ) -> OrderSide | None:
        """Return the FMZ side when both crosses occur on the same bar."""
        required = (
            previous_close,
            previous_rsi,
            current_rsi,
            previous_upper,
            current_upper,
            previous_lower,
            current_lower,
        )
        if any(value is None for value in required):
            return None
        long_signal = (
            previous_rsi <= oversold
            and current_rsi > oversold
            and previous_close <= previous_lower
            and current_close > current_lower
        )
        if long_signal:
            return OrderSide.BUY
        short_signal = (
            previous_rsi >= overbought
            and current_rsi < overbought
            and previous_close >= previous_upper
            and current_close < current_upper
        )
        return OrderSide.SELL if short_signal else None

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._pending_reversal = None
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.rsi.reset()
        self.bollinger.reset()
        self._previous_close = None
        self._previous_rsi = None
        self._previous_upper = None
        self._previous_lower = None
        self._pending_reversal = None
        self._exit_pending = False
        self._latest_price = None
