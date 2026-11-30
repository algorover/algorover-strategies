from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "stochastic-rsi-double-strategy"


class StochasticRsiDoubleStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configure the combined slow stochastic and RSI strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    stochastic_length: PositiveInt = 14
    stochastic_overbought: PositiveFloat = 80.0
    stochastic_oversold: PositiveFloat = 20.0
    stochastic_k_smoothing: PositiveInt = 3
    stochastic_d_smoothing: PositiveInt = 3
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00075065
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0009008


class _RollingSma:
    """Maintain a Pine-compatible rolling arithmetic mean."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque()
        self.total = 0.0

    def update(self, value: float) -> float | None:
        self.values.append(value)
        self.total += value
        if len(self.values) > self.period:
            self.total -= self.values.popleft()
        if len(self.values) < self.period:
            return None
        return self.total / self.period

    def reset(self) -> None:
        self.values.clear()
        self.total = 0.0


class _PineRsi:
    """Calculate RSI with Pine's Wilder moving-average initialization."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.previous_close: float | None = None
        self.seed_gains: list[float] = []
        self.seed_losses: list[float] = []
        self.average_gain: float | None = None
        self.average_loss: float | None = None

    def update(self, close: float) -> float | None:
        if self.previous_close is None:
            self.previous_close = close
            return None

        change = close - self.previous_close
        self.previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)

        if self.average_gain is None or self.average_loss is None:
            self.seed_gains.append(gain)
            self.seed_losses.append(loss)
            if len(self.seed_gains) < self.period:
                return None
            self.average_gain = sum(self.seed_gains) / self.period
            self.average_loss = sum(self.seed_losses) / self.period
        else:
            self.average_gain = ((self.period - 1) * self.average_gain + gain) / self.period
            self.average_loss = ((self.period - 1) * self.average_loss + loss) / self.period

        if self.average_loss == 0.0:
            return 100.0 if self.average_gain > 0.0 else 0.0
        relative_strength = self.average_gain / self.average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)

    def reset(self) -> None:
        self.previous_close = None
        self.seed_gains.clear()
        self.seed_losses.clear()
        self.average_gain = None
        self.average_loss = None


class StochasticRsiDoubleStrategy(Strategy):
    """Reverse on simultaneous slow-stochastic and RSI entry crossings.

    Managed runtime (Strategy Refactor V3): opening orders go only through the shared
    capital-fraction decision with the Runtime exposure snapshot (replacing the fixed
    ``trade_size`` 1 SOL and the doubled reversal order). An opposite signal closes the
    open position reduce-only first and opens only after ``on_position_closed`` proves
    the account flat with nothing pending. The added ``stop_loss_pct`` loss exit (not in
    the source) closes reduce-only when a completed bar breaches the percentage from the
    actual average entry price, then latches until flat with nothing pending.
    """

    def __init__(self, config: StochasticRsiDoubleStrategyConfig) -> None:
        super().__init__(config)
        if config.stochastic_oversold >= config.stochastic_overbought:
            raise ValueError("stochastic_oversold must be less than stochastic_overbought")
        if config.rsi_oversold >= config.rsi_overbought:
            raise ValueError("rsi_oversold must be less than rsi_overbought")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.highs: deque[float] = deque(maxlen=config.stochastic_length)
        self.lows: deque[float] = deque(maxlen=config.stochastic_length)
        self.k_average = _RollingSma(config.stochastic_k_smoothing)
        self.d_average = _RollingSma(config.stochastic_d_smoothing)
        self.rsi = _PineRsi(config.rsi_length)
        self.previous_k: float | None = None
        self.previous_d: float | None = None
        self.previous_rsi: float | None = None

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
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signal = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if not signal or self._has_pending():
            return
        if (signal > 0 and is_long) or (signal < 0 and is_short):
            return
        side = OrderSide.BUY if signal > 0 else OrderSide.SELL
        close = bar.close.as_double()
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _advance(self, bar: Bar, *, trade: bool) -> int:
        return self._update_indicators(bar)

    def _update_indicators(self, bar: Bar) -> int:
        """Update source indicators and return the entry direction as -1, 0, or 1."""
        close = bar.close.as_double()
        self.highs.append(bar.high.as_double())
        self.lows.append(bar.low.as_double())

        current_k: float | None = None
        current_d: float | None = None
        if len(self.highs) == self.config.stochastic_length:
            highest = max(self.highs)
            lowest = min(self.lows)
            raw_k = 0.0 if highest == lowest else 100.0 * (close - lowest) / (highest - lowest)
            current_k = self.k_average.update(raw_k)
            if current_k is not None:
                current_d = self.d_average.update(current_k)
        current_rsi = self.rsi.update(close)

        result = self._signal_direction(
            previous_k=self.previous_k,
            current_k=current_k,
            previous_d=self.previous_d,
            current_d=current_d,
            previous_rsi=self.previous_rsi,
            current_rsi=current_rsi,
            stochastic_overbought=self.config.stochastic_overbought,
            stochastic_oversold=self.config.stochastic_oversold,
            rsi_overbought=self.config.rsi_overbought,
            rsi_oversold=self.config.rsi_oversold,
        )
        if current_k is not None:
            self.previous_k = current_k
        if current_d is not None:
            self.previous_d = current_d
        if current_rsi is not None:
            self.previous_rsi = current_rsi
        return result

    @staticmethod
    def _signal_direction(
        *,
        previous_k: float | None,
        current_k: float | None,
        previous_d: float | None,
        current_d: float | None,
        previous_rsi: float | None,
        current_rsi: float | None,
        stochastic_overbought: float,
        stochastic_oversold: float,
        rsi_overbought: float,
        rsi_oversold: float,
    ) -> int:
        """Return the FMZ entry direction while preserving strict thresholds."""
        values = (previous_k, current_k, previous_d, current_d, previous_rsi, current_rsi)
        if any(value is None for value in values):
            return 0
        assert previous_k is not None and current_k is not None
        assert previous_d is not None and current_d is not None
        assert previous_rsi is not None and current_rsi is not None
        if (
            previous_k <= previous_d
            and current_k > current_d
            and current_k < stochastic_oversold
            and previous_rsi <= rsi_oversold
            and current_rsi > rsi_oversold
        ):
            return 1
        if (
            previous_k >= previous_d
            and current_k < current_d
            and current_k > stochastic_overbought
            and previous_rsi >= rsi_overbought
            and current_rsi < rsi_overbought
        ):
            return -1
        return 0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.highs.clear()
        self.lows.clear()
        self.k_average.reset()
        self.d_average.reset()
        self.rsi.reset()
        self.previous_k = None
        self.previous_d = None
        self.previous_rsi = None
        self._exit_pending = False
        self._deferred_entry = None
