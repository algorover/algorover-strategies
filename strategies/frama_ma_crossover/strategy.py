from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import exp, log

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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "frama-ma-crossover"


class FramaMaCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 13
    slow_length: PositiveInt = 26
    frama_length: PositiveInt = 16
    fast_constant: PositiveInt = 1
    slow_constant: PositiveInt = 198
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 30


class FramaMaCrossover(Strategy):
    """Port the long-only FRAMA and SMA crossover from FMZ strategy 438806.

    A bullish SMA crossover enters only while FRAMA is below the close. The
    position closes on a bearish SMA crossover or when FRAMA crosses from at
    or above the close to below it, matching the Pine operands exactly.

    Managed runtime contract: one long position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. The legacy
    ``notional_fraction=1.0`` maps to ``order_fraction=1.0`` at 1x with a full
    envelope, so new entries are rejected while current equity is below the
    level needed. The source has no price stop, so a ``stop_loss_pct`` stop
    from the actual average fill is checked on completed bars; it cancels
    orders and latches reduce-only closes until actually flat.
    """

    def __init__(self, config: FramaMaCrossoverConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._exit_pending = False
        if config.fast_constant > config.slow_constant:
            raise ValueError("fast_constant must be less than or equal to slow_constant")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_sma = SimpleMovingAverage(int(config.fast_length))
        self._slow_sma = SimpleMovingAverage(int(config.slow_length))
        history_size = int(config.frama_length) + max(1, int(config.frama_length) // 2)
        self._highs: deque[float] = deque(maxlen=history_size)
        self._lows: deque[float] = deque(maxlen=history_size)
        self._frama = 0.0
        self._previous_dimension = 0.0
        self._previous_values: tuple[float, float, float, float] | None = None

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
            self._advance(
                high=data.high.as_double(),
                low=data.low.as_double(),
                close=data.close.as_double(),
                emit_signal=False,
            )

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        entry_signal, exit_signal = self._advance(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            emit_signal=True,
        )
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        loss_stop = is_long and self._loss_stop_hit(
            long=True, high=bar.high.as_double(), low=bar.low.as_double(),
        )
        if self._exit_pending or loss_stop or is_short:
            self._run_exit_latch(is_long, is_short)
            return
        if self._has_pending():
            return
        if exit_signal:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if entry_signal and not is_long:
            self._enter(bar.close.as_double())

    def _advance(
        self,
        *,
        high: float,
        low: float,
        close: float,
        emit_signal: bool,
    ) -> tuple[bool, bool]:
        previous = self._previous_values
        self._fast_sma.update_raw(close)
        self._slow_sma.update_raw(close)
        frama = self._update_frama(high=high, low=low, price=(high + low) / 2.0)

        if not self._fast_sma.initialized or not self._slow_sma.initialized:
            return False, False

        current = (float(self._fast_sma.value), float(self._slow_sma.value), frama, close)
        self._previous_values = current
        if not emit_signal or previous is None:
            return False, False
        return self._signals(previous, current)

    def _update_frama(self, *, high: float, low: float, price: float) -> float:
        self._highs.append(high)
        self._lows.append(low)
        length = int(self.config.frama_length)
        half = max(1, length // 2)

        dimension = self._previous_dimension
        if len(self._highs) >= length + half:
            highs = list(self._highs)
            lows = list(self._lows)
            n1 = (max(highs[-half:]) - min(lows[-half:])) / half
            second_end = len(highs) - half
            second_start = second_end - length
            n2 = (
                max(highs[second_start:second_end]) - min(lows[second_start:second_end])
            ) / half
            n3 = (max(highs[-length:]) - min(lows[-length:])) / length
            if n1 > 0.0 and n2 > 0.0 and n3 > 0.0:
                dimension = (log(n1 + n2) - log(n3)) / log(2.0)

        self._previous_dimension = dimension
        slow_constant = int(self.config.slow_constant)
        alpha1 = exp(log(2.0 / (slow_constant + 1.0)) * (dimension - 1.0))
        old_alpha = min(1.0, max(0.01, alpha1))
        old_n = (2.0 - old_alpha) / old_alpha
        period = (
            (slow_constant - int(self.config.fast_constant)) * (old_n - 1.0)
            / (slow_constant - 1.0)
            + int(self.config.fast_constant)
            if slow_constant > 1
            else float(self.config.fast_constant)
        )
        raw_alpha = 2.0 / (period + 1.0)
        alpha = min(1.0, max(2.0 / (slow_constant + 1.0), raw_alpha))
        self._frama = (1.0 - alpha) * self._frama + alpha * price
        return self._frama

    @classmethod
    def _signals(
        cls,
        previous: tuple[float, float, float, float],
        current: tuple[float, float, float, float],
    ) -> tuple[bool, bool]:
        """Return entry and exit decisions using the original Pine operands."""
        bullish_cross = cls._crossed_above(
            previous[0], previous[1], current[0], current[1]
        )
        bearish_cross = cls._crossed_above(
            previous[1], previous[0], current[1], current[0]
        )
        frama_crossunder_close = cls._crossed_below(
            previous[2], previous[3], current[2], current[3]
        )
        return bullish_cross and current[2] < current[3], bearish_cross or frama_crossunder_close

    @staticmethod
    def _crossed_above(
        previous_left: float,
        previous_right: float,
        current_left: float,
        current_right: float,
    ) -> bool:
        return previous_left <= previous_right and current_left > current_right

    @staticmethod
    def _crossed_below(
        previous_left: float,
        previous_right: float,
        current_left: float,
        current_right: float,
    ) -> bool:
        return previous_left >= previous_right and current_left < current_right

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    # ------------------------------------------------------------ risk exits

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_fill(self) -> float:
        return max((float(p.avg_px_open) for p in self._open_positions()), default=0.0)

    def _loss_stop_hit(self, *, long: bool, high: float, low: float) -> bool:
        """Percent stop from the actual average fill; fails closed without a fill price."""
        average = self._average_fill()
        if average <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if long:
            return low * 100.0 <= average * (100.0 - pct)
        return high * 100.0 >= average * (100.0 + pct)

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

    def _quantity(self, price: float) -> Quantity | None:
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast_sma.reset()
        self._slow_sma.reset()
        self._highs.clear()
        self._lows.clear()
        self._frama = 0.0
        self._previous_dimension = 0.0
        self._previous_values = None
        self._exit_pending = False
