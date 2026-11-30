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
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-thrust-trading-algorithm-ps4"


class DualThrustTradingAlgorithmPs4Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ Dual Thrust PS4 signal."""

    instrument_id: InstrumentId
    bar_type: BarType
    lookback_m: PositiveInt = 5
    lookback_n: PositiveInt = 14
    coefficient: PositiveFloat = 0.9
    trend_discount: PositiveFloat = 0.55
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0007513
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00091


class DualThrustTradingAlgorithmPs4(Strategy):
    """Trade the default FMZ Algo #1 and Original trend-rule reversal signal.

    The source changes signal state at completed-bar close. It emits a trade
    signal only when the breakout state reverses, so the first observed
    breakout initializes state without opening a position. The opposite signal
    closes the position reduce-only first and opens the new side in
    ``on_position_closed`` only when flat with no pending orders. Entries go only
    through the shared managed capital-fraction decision with the Runtime exposure
    snapshot (the source fixed 1-unit size maps to ``order_fraction``). The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar breaches the percentage from the actual average entry, then
    latches (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open
    reversal, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DualThrustTradingAlgorithmPs4Config) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self._bars: deque[Bar] = deque(maxlen=max(config.lookback_m, config.lookback_n) + 1)
        self._state = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._bars.append(data)

    @staticmethod
    def _original_coefficients(
        opening: float,
        close: float,
        previous_opening: float,
        previous_close: float,
        coefficient: float,
        discount: float,
    ) -> tuple[float, float]:
        """Return the FMZ upper and lower coefficients for the current trend."""
        price_change = close - opening
        previous_change = previous_close - previous_opening
        uptrend = price_change > 0 or (price_change == 0 and previous_change > 0)
        downtrend = price_change < 0 or (price_change == 0 and previous_change < 0)
        upper_coefficient = coefficient
        lower_coefficient = coefficient
        if uptrend:
            upper_coefficient *= discount
            lower_coefficient *= 1.0 + discount
        if downtrend:
            upper_coefficient *= 1.0 + discount
            lower_coefficient *= discount
        return upper_coefficient, lower_coefficient

    @staticmethod
    def _algo_one_levels(
        opening: float,
        prior_highs: list[float],
        prior_lows: list[float],
        prior_closes: list[float],
        upper_coefficient: float,
        lower_coefficient: float,
    ) -> tuple[float, float]:
        """Return upper and lower triggers using prior completed bars only."""
        trading_range = max(max(prior_highs) - min(prior_closes), max(prior_closes) - min(prior_lows))
        return (
            opening + upper_coefficient * trading_range,
            opening - lower_coefficient * trading_range,
        )

    @staticmethod
    def _next_state(previous_state: int, close: float, upper: float, lower: float) -> tuple[int, int]:
        """Return ``(new_state, signal)`` where signal is -1, 0, or 1."""
        if close >= upper:
            new_state = 1
        elif close <= lower:
            new_state = -1
        else:
            new_state = previous_state
        signal = new_state if previous_state != 0 and new_state != previous_state else 0
        return new_state, signal

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        lookback = int(self.config.lookback_m)
        if len(self._bars) < lookback:
            self._bars.append(bar)
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                self._bars.append(bar)
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            self._bars.append(bar)
            return
        desired_side = self._signal(bar)
        self._bars.append(bar)
        if desired_side is None:
            return
        if (desired_side == OrderSide.BUY and is_long) or (
            desired_side == OrderSide.SELL and is_short
        ):
            return
        if in_position:
            self._deferred_entry = (desired_side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(desired_side, close)

    def on_position_closed(self, event) -> None:
        """Submit the reversal entry only after the existing position is flat."""
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, close = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, close)

    def _signal(self, bar: Bar) -> OrderSide | None:
        """Advance the source breakout state; return the reversal side, if any."""
        lookback = int(self.config.lookback_m)
        prior = list(self._bars)[-lookback:]
        opening = bar.open.as_double()
        close = bar.close.as_double()
        previous = prior[-1]
        upper_coefficient, lower_coefficient = self._original_coefficients(
            opening,
            close,
            previous.open.as_double(),
            previous.close.as_double(),
            float(self.config.coefficient),
            float(self.config.trend_discount),
        )
        upper, lower = self._algo_one_levels(
            opening,
            [item.high.as_double() for item in prior],
            [item.low.as_double() for item in prior],
            [item.close.as_double() for item in prior],
            upper_coefficient,
            lower_coefficient,
        )
        self._state, signal = self._next_state(self._state, close, upper, lower)
        if signal == 0:
            return None
        return OrderSide.BUY if signal > 0 else OrderSide.SELL

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until flat with nothing pending."""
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
            # Net position without a strategy position record: exit rather than hold.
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, close: float) -> None:
        quantity = self._qty(close)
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
        self._bars.clear()
        self._state = 0
        self._exit_pending = False
        self._deferred_entry = None
