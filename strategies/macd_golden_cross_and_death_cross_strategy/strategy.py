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

STRATEGY_SLUG = "macd-golden-cross-and-death-cross-strategy"


STOP_LOSS_PCT_MIN = 0.1
STOP_LOSS_PCT_MAX = 99.99


def _validate_managed(config) -> None:
    """Reject configurations that break the static V3 sizing invariants."""
    if config.leverage < 1.0:
        raise ValueError("leverage must be >= 1")
    if config.max_total_exposure_fraction > 1.0:
        raise ValueError("max_total_exposure_fraction must be <= 1")
    if config.order_fraction > config.max_total_exposure_fraction:
        raise ValueError("order_fraction must not exceed max_total_exposure_fraction")


def _validate_stop(value: float, name: str = "stop_loss_pct") -> None:
    if not STOP_LOSS_PCT_MIN <= float(value) <= STOP_LOSS_PCT_MAX:
        raise ValueError(f"{name} must be within [{STOP_LOSS_PCT_MIN}, {STOP_LOSS_PCT_MAX}]")


class MacdGoldenCrossAndDeathCrossStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configure the source MACD long-entry and long-exit strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    signal_length: PositiveInt = 9
    buy_sell_enabled: bool = True
    warmup_days: PositiveInt = 2
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00077


class _RollingSma:
    """Maintain the complete arithmetic-mean seed required by the EMA."""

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


class _RollingEma:
    """Update a Pine-compatible EMA after a complete simple-mean seed."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.seed = _RollingSma(period)
        self.value: float | None = None
        self.alpha = 2.0 / (period + 1.0)

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.value = self.seed.update(value)
            return self.value
        self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.seed.reset()
        self.value = None


class MacdGoldenCrossAndDeathCrossStrategy(Strategy):
    """Enter long on a MACD golden cross and close it on a death cross.

    Managed runtime contract (Strategy Refactor V3): one long position, no adds. The
    source fixed 1-contract entry is mapped to ``order_fraction`` of ``initial_capital x
    leverage`` (1 HYPE at the benchmark-window median close) and sized by the shared
    capital-fraction decision with the Runtime exposure snapshot. The death-cross exit
    and the added ``stop_loss_pct`` loss exit from the actual average fill cancel open
    orders and latch reduce-only closes until actually flat.
    """

    def __init__(self, config: MacdGoldenCrossAndDeathCrossStrategyConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        _validate_managed(config)
        _validate_stop(config.stop_loss_pct)

        self.instrument: Instrument | None = None
        self.fast_ema = _RollingEma(config.fast_length)
        self.slow_ema = _RollingEma(config.slow_length)
        self.signal_ema = _RollingEma(config.signal_length)
        self.previous_macd: float | None = None
        self.previous_signal: float | None = None
        self._exit_pending = False
        self._deferred_entry = None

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
            self._update_indicators(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        signal = self._update_indicators(bar.close.as_double())
        if self._exit_pending and self._latch_exit():
            return
        if self._has_pending():
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (is_long or is_short) and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._latch_exit()
            return
        if not self.config.buy_sell_enabled or signal == 0:
            return

        action = self._action_for_signal(signal, is_long=is_long, is_short=is_short)
        if action == "enter_long":
            self._enter(OrderSide.BUY, bar.close.as_double())
        elif action == "exit_long":
            self._latch_exit()

    def _update_indicators(self, close: float) -> int:
        """Update MACD state and return 1, -1, or 0 for the source crossing."""
        fast = self.fast_ema.update(close)
        slow = self.slow_ema.update(close)
        macd = None if fast is None or slow is None else fast - slow
        signal = None if macd is None else self.signal_ema.update(macd)
        result = self._signal_direction(
            previous_macd=self.previous_macd,
            previous_signal=self.previous_signal,
            current_macd=macd,
            current_signal=signal,
        )
        if macd is not None and signal is not None:
            self.previous_macd = macd
            self.previous_signal = signal
        return result

    @staticmethod
    def _signal_direction(
        *,
        previous_macd: float | None,
        previous_signal: float | None,
        current_macd: float | None,
        current_signal: float | None,
    ) -> int:
        """Return the strict crossover direction used by the Pine source."""
        if None in (previous_macd, previous_signal, current_macd, current_signal):
            return 0
        assert previous_macd is not None
        assert previous_signal is not None
        assert current_macd is not None
        assert current_signal is not None
        if previous_macd <= previous_signal and current_macd > current_signal:
            return 1
        if previous_macd >= previous_signal and current_macd < current_signal:
            return -1
        return 0

    @staticmethod
    def _action_for_signal(signal: int, *, is_long: bool, is_short: bool) -> str | None:
        """Map a crossing and position state to a long-only source action."""
        if signal > 0 and not is_long and not is_short:
            return "enter_long"
        if signal < 0 and is_long:
            return "exit_long"
        return None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry runs on this path.
        """
        self._exit_pending = True
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill, checked on completed bars.

        A net position without a strategy position record (e.g. after a restart) has no
        recoverable entry, so it is treated as hit and closed rather than left unprotected.
        """
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast_ema.reset()
        self.slow_ema.reset()
        self.signal_ema.reset()
        self.previous_macd = None
        self.previous_signal = None
        self._exit_pending = False
