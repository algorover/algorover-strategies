from __future__ import annotations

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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def signal_flags(
    *,
    previous_short_ma: float,
    previous_long_ma: float,
    short_ma: float,
    long_ma: float,
    rsi: float,
) -> tuple[bool, bool]:
    """Return the source long and short signals in that order."""
    crossed_above = previous_short_ma <= previous_long_ma and short_ma > long_ma
    crossed_below = previous_short_ma >= previous_long_ma and short_ma < long_ma
    return crossed_above and rsi > 50.0, crossed_below and rsi < 50.0


def protective_prices(
    close: float,
    stop_loss_ratio: float,
    take_profit_ratio: float,
    *,
    is_long: bool,
) -> tuple[float, float]:
    """Return close-relative stop and take-profit prices for one position side."""
    if is_long:
        return close * (1.0 - stop_loss_ratio), close * (1.0 + take_profit_ratio)
    return close * (1.0 + stop_loss_ratio), close * (1.0 - take_profit_ratio)


STRATEGY_SLUG = "moving-average-crossover-rsi"


class MovingAverageCrossoverRsiConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_ma_period: PositiveInt = 9
    long_ma_period: PositiveInt = 21
    rsi_period: PositiveInt = 14
    rsi_overbought: PositiveInt = 70
    rsi_oversold: PositiveInt = 30
    stop_loss_ratio: PositiveFloat = 0.01
    take_profit_ratio: PositiveFloat = 0.02
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 21
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.7671


class MovingAverageCrossoverRsiStrategy(Strategy):
    """Trade daily SMA crossovers confirmed by RSI momentum.

    The legacy fixed order quantity is replaced by the shared capital-fraction sizing.
    The source close-relative stop-loss/take-profit is kept; because it is re-anchored
    to every completed close it is not a loss exit from the entry, so an entry-based
    ``stop_loss_pct`` is added.

    Managed runtime contract (Strategy Refactor V3): openings are sized by the shared
    capital-fraction decision with the Runtime exposure snapshot. A reversal closes the
    opposite position reduce-only first and opens only once flat with nothing pending.
    The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar breaches the percentage from the actual average entry price, then
    latches until flat with nothing pending; no entry on that path.
    """

    def __init__(self, config: MovingAverageCrossoverRsiConfig) -> None:
        super().__init__(config)
        if config.short_ma_period >= config.long_ma_period:
            raise ValueError("short_ma_period must be less than long_ma_period")
        if config.rsi_oversold > 50:
            raise ValueError("rsi_oversold must be <= 50")
        if config.rsi_overbought < 50 or config.rsi_overbought > 100:
            raise ValueError("rsi_overbought must be between 50 and 100")
        if not 0.001 <= config.stop_loss_ratio < 1.0:
            raise ValueError("stop_loss_ratio must be at least 0.001 and below 1")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._short_ma = SimpleMovingAverage(int(config.short_ma_period))
        self._long_ma = SimpleMovingAverage(int(config.long_ma_period))
        self._rsi = RelativeStrengthIndex(int(config.rsi_period), ma_type=MovingAverageType.WILDER)
        self._previous_short_ma: float | None = None
        self._previous_long_ma: float | None = None
        self._stop_price: float | None = None
        self._take_profit_price: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        # A reversal that could not open before the next bar is stale; the new bar decides.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        direction = self._update_signal(bar)
        if self._risk_exit(bar):
            self._clear_protection()
            return
        pending = self._has_pending()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        # Pine recalculates these exit prices from each completed close. The stored
        # values therefore protect the following bar, including gaps and intrabar extremes.
        exited = False
        if (is_long and self._long_exit_hit(low, high)) or (
            is_short and self._short_exit_hit(low, high)
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_protection()
            exited = True
            is_long = is_short = False

        if direction is not None and not pending:
            side = OrderSide.BUY if direction == "LONG" else OrderSide.SELL
            if exited:
                # The protective close is in flight: open only once flat with nothing pending.
                self._deferred_entry = (side, close)
            else:
                self._reverse_to(side, close)
            is_long, is_short = direction == "LONG", direction == "SHORT"

        if is_long or is_short:
            self._stop_price, self._take_profit_price = protective_prices(
                close,
                float(self.config.stop_loss_ratio),
                float(self.config.take_profit_ratio),
                is_long=is_long,
            )

    def _update_signal(self, bar: Bar) -> str | None:
        """Advance the indicators and return ``LONG``, ``SHORT`` or no completed-bar action."""
        long_signal, short_signal = self._advance(bar)
        if long_signal:
            return "LONG"
        if short_signal:
            return "SHORT"
        return None

    def _advance(self, bar: Bar) -> tuple[bool, bool]:
        close = bar.close.as_double()
        previous_short = float(self._short_ma.value) if self._short_ma.initialized else self._previous_short_ma
        previous_long = float(self._long_ma.value) if self._long_ma.initialized else self._previous_long_ma
        self._short_ma.update_raw(close)
        self._long_ma.update_raw(close)
        self._rsi.update_raw(close)

        signals = (False, False)
        if (
            self._short_ma.initialized
            and self._long_ma.initialized
            and self._rsi.initialized
            and previous_short is not None
            and previous_long is not None
        ):
            signals = signal_flags(
                previous_short_ma=previous_short,
                previous_long_ma=previous_long,
                short_ma=float(self._short_ma.value),
                long_ma=float(self._long_ma.value),
                rsi=float(self._rsi.value),
            )

        if self._short_ma.initialized:
            self._previous_short_ma = float(self._short_ma.value)
        if self._long_ma.initialized:
            self._previous_long_ma = float(self._long_ma.value)
        return signals

    def _long_exit_hit(self, low: float, high: float) -> bool:
        return bool(
            self._stop_price is not None
            and self._take_profit_price is not None
            and (low <= self._stop_price or high >= self._take_profit_price)
        )

    def _short_exit_hit(self, low: float, high: float) -> bool:
        return bool(
            self._stop_price is not None
            and self._take_profit_price is not None
            and (high >= self._stop_price or low <= self._take_profit_price)
        )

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

    def _clear_protection(self) -> None:
        self._stop_price = None
        self._take_profit_price = None

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._short_ma.reset()
        self._long_ma.reset()
        self._rsi.reset()
        self._previous_short_ma = None
        self._previous_long_ma = None
        self._clear_protection()
        self._exit_pending = False
        self._deferred_entry = None
