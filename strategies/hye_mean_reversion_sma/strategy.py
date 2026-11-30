from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class _Signals:
    enter_long: bool = False
    exit_long: bool = False
    enter_short: bool = False
    exit_short: bool = False


class _RsiEma:
    """Pine-compatible Wilder RSI followed by an EMA."""

    def __init__(self, rsi_period: int, ema_period: int = 5) -> None:
        self.rsi_period = rsi_period
        self.ema_period = ema_period
        self._previous: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self.value: float | None = None

    def update(self, source: float) -> float | None:
        if self._previous is None:
            self._previous = source
            return None

        change = source - self._previous
        self._previous = source
        gain = max(change, 0.0)
        loss = max(-change, 0.0)

        if self._average_gain is None or self._average_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self.rsi_period:
                return None
            self._average_gain = sum(self._seed_gains) / self.rsi_period
            self._average_loss = sum(self._seed_losses) / self.rsi_period
        else:
            weight = float(self.rsi_period)
            self._average_gain = ((weight - 1.0) * self._average_gain + gain) / weight
            self._average_loss = ((weight - 1.0) * self._average_loss + loss) / weight

        if self._average_loss == 0.0:
            rsi = 50.0 if self._average_gain == 0.0 else 100.0
        elif self._average_gain == 0.0:
            rsi = 0.0
        else:
            relative_strength = self._average_gain / self._average_loss
            rsi = 100.0 - 100.0 / (1.0 + relative_strength)

        alpha = 2.0 / (self.ema_period + 1.0)
        self.value = rsi if self.value is None else alpha * rsi + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self._previous = None
        self._seed_gains.clear()
        self._seed_losses.clear()
        self._average_gain = None
        self._average_loss = None
        self.value = None


def _evaluate_signals(
    *,
    previous_small: float,
    previous_big: float,
    current_small: float,
    current_big: float,
    rsi_ema: float,
    percent_below_to_buy: float,
    percent_above_to_sell: float,
    rsi_level_for_buy: float,
    rsi_level_for_sell: float,
    trade_direction: str,
) -> _Signals:
    """Evaluate the four Pine crossing rules from consecutive bar values."""
    previous_buy = (100.0 - percent_below_to_buy) / 100.0 * previous_big
    current_buy = (100.0 - percent_below_to_buy) / 100.0 * current_big
    previous_sell = (100.0 + percent_above_to_sell) / 100.0 * previous_big
    current_sell = (100.0 + percent_above_to_sell) / 100.0 * current_big

    crossunder_buy = current_small < current_buy and previous_small >= previous_buy
    crossover_sell = current_small > current_sell and previous_small <= previous_sell
    crossover_big = current_small > current_big and previous_small <= previous_big
    crossunder_big = current_small < current_big and previous_small >= previous_big
    long_ok = trade_direction in {"Long Only", "Both"}
    short_ok = trade_direction in {"Short Only", "Both"}
    return _Signals(
        enter_long=crossunder_buy and rsi_ema < rsi_level_for_buy and long_ok,
        exit_long=crossover_big,
        enter_short=crossover_sell and rsi_ema > rsi_level_for_sell and short_ok,
        exit_short=crossunder_big,
    )


STRATEGY_SLUG = "hye-mean-reversion-sma"


class HyeMeanReversionSmaConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    trade_direction: str = "Long Only"
    small_ma_period: PositiveInt = 2
    big_ma_period: PositiveInt = 5
    percent_below_to_buy: float = 3.0
    percent_above_to_sell: float = 3.0
    rsi_period: PositiveInt = 2
    rsi_level_for_buy: float = 30.0
    rsi_level_for_sell: float = 70.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class HyeMeanReversionSma(Strategy):
    """HYE dual-offset SMA mean-reversion strategy from FMZ 435520.

    Entries use offset crossings filtered by a five-period EMA of Wilder RSI.
    Each side exits when the fast SMA crosses the unshifted slow SMA.

    Managed runtime: openings go only through the shared capital-fraction decision
    with the Runtime exposure snapshot (legacy 100% sizing maps to order_fraction 1
    at leverage 1, so entries are rejected while current equity is below the
    initial capital). An opposite entry closes the open position reduce-only first
    and opens in ``on_position_closed`` only once actually flat with no pending
    orders. The added ``stop_loss_pct`` loss exit (not in the source) is measured
    from the actual average fill on completed bars and latches (cancel orders,
    keep closing reduce-only) until flat with nothing pending. A net position
    without a strategy position record is closed rather than held unprotected.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: HyeMeanReversionSmaConfig) -> None:
        super().__init__(config)
        if config.trade_direction not in {"Long Only", "Short Only", "Both"}:
            raise ValueError("trade_direction must be Long Only, Short Only, or Both")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        if config.percent_below_to_buy < 0.0 or config.percent_above_to_sell < 0.0:
            raise ValueError("offset percentages must be non-negative")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._small_ma = SimpleMovingAverage(int(config.small_ma_period))
        self._big_ma = SimpleMovingAverage(int(config.big_ma_period))
        self._rsi_ema = _RsiEma(int(config.rsi_period), 5)
        self._previous_small: float | None = None
        self._previous_big: float | None = None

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
        signals = self._advance(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        stop_hit = (is_long or is_short) and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            self._latch_exit(is_long or is_short)
            return
        if signals is None or self._has_pending():
            return

        close = bar.close.as_double()

        if signals.enter_long and not is_long:
            self._enter_or_defer(OrderSide.BUY, close, opposite_open=is_short)
            return
        if signals.enter_short and not is_short:
            self._enter_or_defer(OrderSide.SELL, close, opposite_open=is_long)
            return
        if is_long and signals.exit_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif is_short and signals.exit_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance(self, bar: Bar) -> _Signals | None:
        source = bar.close.as_double()
        self._small_ma.update_raw(source)
        self._big_ma.update_raw(source)
        rsi_ema = self._rsi_ema.update(source)
        if not (self._small_ma.initialized and self._big_ma.initialized) or rsi_ema is None:
            return None

        current_small = float(self._small_ma.value)
        current_big = float(self._big_ma.value)
        signals = None
        if self._previous_small is not None and self._previous_big is not None:
            signals = _evaluate_signals(
                previous_small=self._previous_small,
                previous_big=self._previous_big,
                current_small=current_small,
                current_big=current_big,
                rsi_ema=rsi_ema,
                percent_below_to_buy=self.config.percent_below_to_buy,
                percent_above_to_sell=self.config.percent_above_to_sell,
                rsi_level_for_buy=self.config.rsi_level_for_buy,
                rsi_level_for_sell=self.config.rsi_level_for_sell,
                trade_direction=self.config.trade_direction,
            )
        self._previous_small = current_small
        self._previous_big = current_big
        return signals

    def _enter_or_defer(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._small_ma.reset()
        self._big_ma.reset()
        self._rsi_ema.reset()
        self._previous_small = None
        self._previous_big = None
