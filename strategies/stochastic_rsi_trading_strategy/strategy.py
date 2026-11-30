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
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "stochastic-rsi-trading-strategy"


class StochasticRsiTradingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration matching the representable FMZ inputs and defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 14
    smooth_k: PositiveInt = 3
    smooth_d: PositiveInt = 3
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.83


class StochasticRsiTradingStrategy(Strategy):
    """Trade Stochastic RSI crosses filtered by SMA spread and session VWAP.

    The FMZ source exposes ``smooth_k`` but does not apply it to ``k``. It also
    calculates the ``smooth_d`` average without using it in a signal. Both
    inputs remain in the config so the source defaults stay representable.
    The source exit orders are commented out. An opposite valid entry reverses the
    net position.

    Managed runtime (Strategy Refactor V3): opening orders go only through the shared
    capital-fraction decision with the Runtime exposure snapshot (replacing the fixed
    ``order_quantity`` 1 BTC and the reversal order that added the open quantity). An
    opposite entry closes reduce-only first and opens only after ``on_position_closed``
    proves the account flat with nothing pending. The added ``stop_loss_pct`` loss exit
    (not in the source) closes reduce-only when a completed bar breaches the percentage
    from the actual average entry price, then latches until flat with nothing pending.
    """

    _SHORT_SMA_PERIOD = 9
    _LONG_SMA_PERIOD = 21
    _OVERSOLD = 30.0
    _OVERBOUGHT = 70.0
    _NANOSECONDS_PER_DAY = 86_400_000_000_000

    def __init__(self, config: StochasticRsiTradingStrategyConfig) -> None:
        super().__init__(config)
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
        self.signal_bar_type = config.bar_type
        self.rsi = RelativeStrengthIndex(config.length, ma_type=MovingAverageType.WILDER)
        self._rsi_values: deque[float] = deque(maxlen=config.length)
        self._k_values: deque[float] = deque(maxlen=config.smooth_d)
        self._closes: deque[float] = deque(maxlen=self._LONG_SMA_PERIOD)
        self._previous_k: float | None = None
        self._session_day: int | None = None
        self._cumulative_price_volume = 0.0
        self._cumulative_volume = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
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
        if signal > 0 and not is_long:
            side = OrderSide.BUY
        elif signal < 0 and not is_short:
            side = OrderSide.SELL
        else:
            return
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
        """Update bar state and return ``1`` long, ``-1`` short, or ``0``."""
        close = bar.close.as_double()
        self._closes.append(close)
        self.rsi.update_raw(close)
        vwap = self._update_vwap(bar)
        if self.rsi.initialized:
            self._rsi_values.append(self.rsi.value)
        current_k = self._stochastic_rsi()
        if current_k is None:
            return 0

        # Pine computes D even though the entry conditions never read it.
        self._k_values.append(current_k)
        if len(self._k_values) >= self.config.smooth_d:
            _unused_d = sum(self._k_values) / len(self._k_values)

        previous_k = self._previous_k
        self._previous_k = current_k
        if len(self._closes) < self._LONG_SMA_PERIOD or vwap is None:
            return 0

        short_values = list(self._closes)[-self._SHORT_SMA_PERIOD :]
        spread = sum(short_values) / len(short_values) - sum(self._closes) / len(self._closes)
        return self.evaluate_signal(previous_k, current_k, spread, close, vwap)

    def _stochastic_rsi(self) -> float | None:
        if len(self._rsi_values) < self.config.length:
            return None
        lowest = min(self._rsi_values)
        highest = max(self._rsi_values)
        if highest == lowest:
            return None
        return 100.0 * (self._rsi_values[-1] - lowest) / (highest - lowest)

    def _update_vwap(self, bar: Bar) -> float | None:
        session_day = bar.ts_event // self._NANOSECONDS_PER_DAY
        if session_day != self._session_day:
            self._session_day = session_day
            self._cumulative_price_volume = 0.0
            self._cumulative_volume = 0.0
        volume = bar.volume.as_double()
        typical_price = (
            bar.high.as_double() + bar.low.as_double() + bar.close.as_double()
        ) / 3.0
        self._cumulative_price_volume += typical_price * volume
        self._cumulative_volume += volume
        if self._cumulative_volume <= 0.0:
            return None
        return self._cumulative_price_volume / self._cumulative_volume

    @classmethod
    def evaluate_signal(
        cls,
        previous_k: float | None,
        current_k: float,
        spread: float,
        close: float,
        vwap: float,
    ) -> int:
        """Return the FMZ entry direction for a completed bar."""
        if previous_k is None:
            return 0
        if previous_k <= cls._OVERSOLD < current_k and spread > 0.0 and close < vwap:
            return 1
        if previous_k >= cls._OVERBOUGHT > current_k and spread < 0.0 and close > vwap:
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.rsi.reset()
        self._rsi_values.clear()
        self._k_values.clear()
        self._closes.clear()
        self._previous_k = None
        self._session_day = None
        self._cumulative_price_volume = 0.0
        self._cumulative_volume = 0.0
        self._exit_pending = False
        self._deferred_entry = None
