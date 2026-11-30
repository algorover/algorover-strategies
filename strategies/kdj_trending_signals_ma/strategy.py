from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import Stochastics
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "kdj-trending-signals-ma"


class KdjTrendingSignalsMaConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the KDJ and moving-average crossover strategy.

    The legacy fixed one-contract entry is replaced by managed sizing:
    ``initial_capital * leverage * order_fraction`` opening notional.
    """

    instrument_id: InstrumentId
    bar_type: BarType
    kdj_length: PositiveInt = 9
    kdj_signal: PositiveInt = 3
    kdj_overbought: PositiveFloat = 80.0
    kdj_oversold: PositiveFloat = 20.0
    long_margin: PositiveFloat = 2.0
    short_margin: PositiveFloat = 2.0
    ma_length: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0186
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.025


class KdjTrendingSignalsMa(Strategy):
    """Trade KDJ extremes confirmed by close-to-SMA crossovers.

    The source exposes margin inputs but never uses them in its calculations or
    orders. They remain in the configuration to preserve the numeric defaults.
    Entries use managed capital-fraction sizing. An opposite signal closes the
    position reduce-only first and opens the new side only once flat with no
    pending orders. The source has no stop; an added ``stop_loss_pct`` stop from
    the actual average fill latches a reduce-only exit until flat.
    """

    def __init__(self, config: KdjTrendingSignalsMaConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        # This matches sma(RSV, signal) followed by sma(K, signal).
        self.stoch = Stochastics(
            config.kdj_length,
            config.kdj_signal,
            config.kdj_signal,
            ma_type=MovingAverageType.SIMPLE,
            d_method="moving_average",
        )
        self._closes: deque[float] = deque(maxlen=int(config.ma_length))
        self._current_close: float | None = None
        self._current_ma: float | None = None
        self._exit_pending = False
        self._pending_reversal: OrderSide | None = None
        self._last_close: float | None = None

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

        previous_close, previous_ma = self._update_indicators(bar)
        current_close = bar.close.as_double()
        self._last_close = current_close
        side = self._current_side()
        # Risk exit runs before indicator readiness and pending-order checks.
        if self._exit_pending or self._stop_breached(
            bar.high.as_double(), bar.low.as_double(), side,
        ):
            self._latch_risk_exit(side)
            return
        if side != 0:
            self._pending_reversal = None
        if (
            not self.stoch.initialized
            or previous_close is None
            or previous_ma is None
            or self._current_ma is None
            or self._has_pending_orders()
        ):
            return

        cross_up, cross_down = self._crosses(
            previous_close,
            previous_ma,
            current_close,
            self._current_ma,
        )
        j_value = 3.0 * self.stoch.value_k - 2.0 * self.stoch.value_d
        close_long, close_short, enter_long, enter_short = self._actions_for_state(
            j_value,
            cross_up,
            cross_down,
            side == 1,
            side == -1,
        )

        entry_side = OrderSide.BUY if enter_long else OrderSide.SELL if enter_short else None
        if close_long or close_short:
            # Close-then-open reversal: the opening is sized only once flat.
            self._pending_reversal = entry_side
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if entry_side is not None:
            self._submit_entry(entry_side, current_close)

    def on_position_closed(self, event) -> None:
        """Open the pending reversal once the reduce-only close left the account flat."""
        side = self._pending_reversal
        if side is None or self._exit_pending or self._last_close is None:
            return
        if self._current_side() != 0 or self._has_pending_orders():
            return
        self._pending_reversal = None
        self._submit_entry(side, self._last_close)

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _stop_breached(self, high: float, low: float, side: int) -> bool:
        """Return whether the completed bar traded through the stop from the actual fill."""
        if side == 0:
            return False
        entry = self._average_entry()
        if entry is None:
            # Position reported without an average entry: fail safe to exit.
            return True
        pct = float(self.config.stop_loss_pct)
        if side == 1:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _latch_risk_exit(self, side: int) -> None:
        """Cancel orders and keep closing reduce-only until flat with no pending orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending_orders():
            self._exit_pending = False

    def _update_indicators(self, bar: Bar) -> tuple[float | None, float | None]:
        """Update KDJ and SMA state, returning the prior close and prior SMA."""

        previous_close = self._current_close
        previous_ma = self._current_ma
        close = bar.close.as_double()
        self.stoch.update_raw(
            bar.high.as_double(),
            bar.low.as_double(),
            close,
        )
        self._closes.append(close)
        self._current_close = close
        self._current_ma = (
            sum(self._closes) / len(self._closes)
            if len(self._closes) == self._closes.maxlen
            else None
        )
        return previous_close, previous_ma

    @staticmethod
    def _crosses(
        previous_close: float,
        previous_ma: float,
        current_close: float,
        current_ma: float,
    ) -> tuple[bool, bool]:
        """Return upward and downward close-to-SMA crossover flags."""

        cross_up = current_close > current_ma and previous_close <= previous_ma
        cross_down = current_close < current_ma and previous_close >= previous_ma
        return cross_up, cross_down

    def _actions_for_state(
        self,
        j_value: float,
        cross_up: bool,
        cross_down: bool,
        is_long: bool,
        is_short: bool,
    ) -> tuple[bool, bool, bool, bool]:
        """Return close-long, close-short, enter-long, and enter-short flags."""

        long_signal = j_value <= float(self.config.kdj_oversold) and cross_up
        short_signal = j_value >= float(self.config.kdj_overbought) and cross_down
        close_long = is_long and short_signal
        close_short = is_short and long_signal
        enter_long = long_signal and not is_long
        enter_short = short_signal and not is_short
        return close_long, close_short, enter_long, enter_short

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, side: OrderSide, price: float) -> None:
        """Submit one managed market entry from a flat account."""
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                reduce_only=False,
            )
        )

    def _quantity(self, price: float):
        """Size one opening order from the Runtime exposure snapshot."""
        assert self.instrument is not None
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
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.stoch.reset()
        self._closes.clear()
        self._current_close = None
        self._current_ma = None
        self._exit_pending = False
        self._pending_reversal = None
        self._last_close = None
