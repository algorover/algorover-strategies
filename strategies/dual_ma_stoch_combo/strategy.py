from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-ma-stoch-combo"


class DualMaStochComboConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable FMZ source defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    ma_period: PositiveInt = 50
    ema_period: PositiveInt = 25
    stoch_period: PositiveInt = 20
    smooth_k: PositiveInt = 2
    smooth_d: PositiveInt = 2
    long_threshold: PositiveFloat = 50.0
    short_threshold: PositiveFloat = 80.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.002
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0024


class DualMaStochCombo(Strategy):
    """Trade close/MA crosses confirmed by the source Stochastic oscillator.

    A long signal requires a close crossover above the SMA while both K and D
    exceed the long threshold. A short signal requires a close crossunder below
    the EMA while both values are below the short threshold. Opposite signals
    reverse the net position, matching Pine ``strategy.entry`` with pyramiding
    disabled. The source defines no stop-loss or take-profit orders.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the legacy fixed 200 USDT ``order_cash`` maps to
    ``order_fraction`` 0.002 of the 100000 USDT preset budget at leverage 1). An opposite
    signal closes the open position reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders; it never opens while
    the opposite side is live. The added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a completed bar breaches the percentage from the actual average
    entry price, then latches (cancel open orders, keep closing) until flat with nothing
    pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DualMaStochComboConfig) -> None:
        super().__init__(config)
        if config.long_threshold > 100.0:
            raise ValueError("long_threshold must be <= 100")
        if config.short_threshold > 100.0:
            raise ValueError("short_threshold must be <= 100")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._closes: deque[float] = deque(maxlen=config.ma_period)
        self._ema_seed: list[float] = []
        self._ema: float | None = None
        self._highs: deque[float] = deque(maxlen=config.stoch_period)
        self._lows: deque[float] = deque(maxlen=config.stoch_period)
        self._raw_stoch: deque[float] = deque(maxlen=config.smooth_k)
        self._k_values: deque[float] = deque(maxlen=config.smooth_d)
        self._previous_close: float | None = None
        self._previous_ma: float | None = None
        self._previous_ema: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        direction = self._process_bar(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
        if direction != 0 and not self._has_pending():
            self._apply_signal(direction, bar.close.as_double())

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _process_bar(self, bar: Bar, trade: bool) -> int:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        ma, ema, k, d = self._update_indicators(high=high, low=low, close=close)
        direction = self._signal_direction(
            previous_close=self._previous_close,
            current_close=close,
            previous_ma=self._previous_ma,
            current_ma=ma,
            previous_ema=self._previous_ema,
            current_ema=ema,
            k=k,
            d=d,
            long_threshold=self.config.long_threshold,
            short_threshold=self.config.short_threshold,
        )
        self._previous_close = close
        self._previous_ma = ma
        self._previous_ema = ema
        return direction if trade else 0

    def _update_indicators(
        self,
        *,
        high: float,
        low: float,
        close: float,
    ) -> tuple[float | None, float | None, float | None, float | None]:
        """Update all bar-close indicators and return ``(SMA, EMA, K, D)``."""
        self._closes.append(close)
        ma = None
        if len(self._closes) == self.config.ma_period:
            ma = sum(self._closes) / self.config.ma_period

        if self._ema is None:
            self._ema_seed.append(close)
            if len(self._ema_seed) == self.config.ema_period:
                self._ema = sum(self._ema_seed) / self.config.ema_period
        else:
            alpha = 2.0 / (self.config.ema_period + 1.0)
            self._ema = alpha * close + (1.0 - alpha) * self._ema

        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) == self.config.stoch_period:
            highest = max(self._highs)
            lowest = min(self._lows)
            raw = 0.0 if highest == lowest else 100.0 * (close - lowest) / (highest - lowest)
            self._raw_stoch.append(raw)
            if len(self._raw_stoch) == self.config.smooth_k:
                self._k_values.append(sum(self._raw_stoch) / self.config.smooth_k)

        k = self._k_values[-1] if self._k_values else None
        d = None
        if len(self._k_values) == self.config.smooth_d:
            d = sum(self._k_values) / self.config.smooth_d
        return ma, self._ema, k, d

    @staticmethod
    def _signal_direction(
        *,
        previous_close: float | None,
        current_close: float,
        previous_ma: float | None,
        current_ma: float | None,
        previous_ema: float | None,
        current_ema: float | None,
        k: float | None,
        d: float | None,
        long_threshold: float,
        short_threshold: float,
    ) -> int:
        """Return 1 for long, -1 for short, or 0 when no source signal exists."""
        if None in (
            previous_close,
            previous_ma,
            current_ma,
            previous_ema,
            current_ema,
            k,
            d,
        ):
            return 0
        assert previous_close is not None
        assert previous_ma is not None
        assert current_ma is not None
        assert previous_ema is not None
        assert current_ema is not None
        assert k is not None
        assert d is not None
        crossed_above_ma = previous_close <= previous_ma and current_close > current_ma
        if crossed_above_ma and k > long_threshold and d > long_threshold:
            return 1
        crossed_below_ema = previous_close >= previous_ema and current_close < current_ema
        if crossed_below_ema and k < short_threshold and d < short_threshold:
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

    def _apply_signal(self, direction: int, price: float) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (direction > 0 and is_long) or (direction < 0 and is_short):
            return
        side = OrderSide.BUY if direction > 0 else OrderSide.SELL
        if is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        )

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
        self._ema_seed.clear()
        self._ema = None
        self._highs.clear()
        self._lows.clear()
        self._raw_stoch.clear()
        self._k_values.clear()
        self._previous_close = None
        self._previous_ma = None
        self._previous_ema = None
        self._exit_pending = False
        self._deferred_entry = None
