from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import isfinite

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


STRATEGY_SLUG = "moving-average-indicator-strategy"


class MovingAverageIndicatorStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configure the source overbought and oversold state strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 10
    buy_band: float = 0.92
    sell_band: float = 0.5
    trade_reverse: bool = False
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.01860175
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.02232


class MovingAverageIndicatorStrategy(Strategy):
    """Follow the persistent direction produced by the FMZ Pine source.

    The legacy fixed trade size (and its doubled reversal order) is replaced by the
    shared capital-fraction sizing.

    Managed runtime contract (Strategy Refactor V3): openings are sized by the shared
    capital-fraction decision with the Runtime exposure snapshot. A reversal closes the
    opposite position reduce-only first and opens only once flat with nothing pending.
    The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar breaches the percentage from the actual average entry price, then
    latches until flat with nothing pending; no entry on that path.
    """

    def __init__(self, config: MovingAverageIndicatorStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._closes: deque[float] = deque(maxlen=config.length + 1)
        self._highs: deque[float] = deque(maxlen=config.length)
        self._lows: deque[float] = deque(maxlen=config.length)
        self._signal_direction = 0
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
            self._advance_direction(
                close=data.close.as_double(),
                high=data.high.as_double(),
                low=data.low.as_double(),
            )

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        # A reversal that could not open before the next bar is stale; the new bar decides.
        self._deferred_entry = None
        direction = self._update_signal(bar)
        if self._risk_exit(bar):
            return
        if direction is None or self._has_pending():
            return
        side = OrderSide.BUY if direction == "LONG" else OrderSide.SELL
        self._reverse_to(side, bar.close.as_double())

    def _update_signal(self, bar: Bar) -> str | None:
        """Advance the source state and return the persistent ``LONG``/``SHORT`` target."""
        target_direction = self._advance_direction(
            close=bar.close.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
        )
        if target_direction == 1:
            return "LONG"
        if target_direction == -1:
            return "SHORT"
        return None

    def _advance_direction(self, *, close: float, high: float, low: float) -> int:
        """Append one bar and return the persistent source direction."""
        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)
        if len(self._closes) <= self.config.length:
            return self._signal_direction

        stochastic = self._stochastic_value(
            close=close,
            highs=tuple(self._highs),
            lows=tuple(self._lows),
        )
        n_res = self._normalized_result(
            close=close,
            lagged_close=self._closes[0],
            stochastic=stochastic,
        )
        self._signal_direction = self._next_direction(
            previous_direction=self._signal_direction,
            normalized_result=n_res,
            buy_band=self.config.buy_band,
            sell_band=self.config.sell_band,
            trade_reverse=self.config.trade_reverse,
        )
        return self._signal_direction

    @staticmethod
    def _stochastic_value(*, close: float, highs: tuple[float, ...], lows: tuple[float, ...]) -> float:
        """Return Pine stoch(close, high, low, length) on a ready window."""
        highest = max(highs)
        lowest = min(lows)
        price_range = highest - lowest
        if price_range == 0.0:
            return float("nan")
        return 100.0 * (close - lowest) / price_range

    @staticmethod
    def _normalized_result(*, close: float, lagged_close: float, stochastic: float) -> float:
        """Apply the source's close-direction transform and return a ratio."""
        if not isfinite(stochastic):
            return float("nan")
        if close > lagged_close:
            return stochastic / 100.0
        return (100.0 - stochastic) / 100.0

    @staticmethod
    def _next_direction(
        *,
        previous_direction: int,
        normalized_result: float,
        buy_band: float,
        sell_band: float,
        trade_reverse: bool,
    ) -> int:
        """Return -1, 0, or 1 using the Pine threshold and reversal rules."""
        # The stored value is the emitted target, so undo reversal before
        # applying Pine's persistent source-state update.
        direction = -previous_direction if trade_reverse else previous_direction
        if isfinite(normalized_result):
            if normalized_result < sell_band:
                direction = -1
            elif normalized_result > buy_band:
                direction = 1
        return -direction if trade_reverse else direction

    def _reverse_to(self, side: OrderSide, price: float) -> None:
        """Open from flat, or close the opposite position first and open once flat."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            # Close reduce-only first; the new side opens only once flat with nothing pending.
            self._deferred_entry = (side, price)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        self._try_deferred_entry()

    def on_order_canceled(self, event) -> None:
        self._try_deferred_entry()

    def _try_deferred_entry(self) -> None:
        deferred = self._deferred_entry
        if deferred is None or self._exit_pending:
            return
        if self._is_in_position() or self._has_pending():
            return
        self._deferred_entry = None
        side, price = deferred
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
            ),
        )

    def _quantity(self, price: float):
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

    def _is_in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )

    def _risk_exit(self, bar: Bar) -> bool:
        """Run the percent stop and exit latch; True while the exit is still in progress."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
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
        """Percent stop from the actual average entry, checked on a completed bar."""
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._signal_direction = 0
        self._exit_pending = False
        self._deferred_entry = None
