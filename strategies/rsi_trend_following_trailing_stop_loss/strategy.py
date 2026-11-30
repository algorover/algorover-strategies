from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def signal_side(
    rsi: float,
    rsi_ma: float,
    previous_rsi_ma: float,
    long_rsi_threshold: float,
    short_rsi_threshold: float,
) -> str | None:
    """Return the source entry side for one completed bar, if any."""
    if rsi > long_rsi_threshold and rsi_ma > previous_rsi_ma:
        return "long"
    if rsi < short_rsi_threshold and rsi_ma < previous_rsi_ma:
        return "short"
    return None


def reversal_exit(
    position_side: str | None,
    rsi: float,
    long_exit_rsi: float,
    short_exit_rsi: float,
) -> bool:
    """Return whether the source RSI reversal rule closes the position."""
    if position_side == "long":
        return rsi < long_exit_rsi
    if position_side == "short":
        return rsi > short_exit_rsi
    return False


def trailing_exit_prices(
    high: float,
    low: float,
    long_take_profit_1: float,
    long_take_profit_2: float,
    short_take_profit_1: float,
    short_take_profit_2: float,
    stop_loss: float,
) -> dict[str, float]:
    """Return the six prices submitted from the latest completed bar."""
    return {
        "long_take_profit_1": high * (1.0 + long_take_profit_1),
        "long_take_profit_2": high * (1.0 + long_take_profit_2),
        "long_stop": low * (1.0 - stop_loss),
        "short_take_profit_1": low * (1.0 - short_take_profit_1),
        "short_take_profit_2": low * (1.0 - short_take_profit_2),
        "short_stop": high * (1.0 + stop_loss),
    }


STRATEGY_SLUG = "rsi-trend-following-trailing-stop-loss"


class RsiTrendFollowingTrailingStopLossConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 4
    rsi_ma_period: PositiveInt = 23
    long_rsi_threshold: PositiveFloat = 68.0
    short_rsi_threshold: PositiveFloat = 28.0
    long_exit_rsi: PositiveFloat = 30.0
    short_exit_rsi: PositiveFloat = 60.0
    long_take_profit_1: PositiveFloat = 0.004
    long_take_profit_2: PositiveFloat = 0.008
    short_take_profit_1: PositiveFloat = 0.004
    short_take_profit_2: PositiveFloat = 0.008
    stop_loss: PositiveFloat = 0.02
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 35
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class RsiTrendFollowingTrailingStopLoss(Strategy):
    """FMZ 434679 migration using completed chart bars.

    The RSI uses Wilder smoothing and its moving average is an SMA. Entry
    signals follow the slope of that SMA, not a price or indicator crossover.
    Exit prices are replaced after each completed bar from that bar's high and
    low, preserving the source's moving stop and profit behavior.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; the resting take-profit and stop orders are reduce-only
    and sized from the actual position. Because those levels are re-anchored to every
    bar, the added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only
    when a completed bar breaches the percentage from the actual average entry price,
    then latches (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: RsiTrendFollowingTrailingStopLossConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not 0.0001 <= config.stop_loss < 1.0:
            raise ValueError("stop_loss must be at least 0.0001 and below 1")
        if config.long_take_profit_1 >= config.long_take_profit_2:
            raise ValueError("long take-profit levels must be increasing")
        if config.short_take_profit_1 >= config.short_take_profit_2:
            raise ValueError("short take-profit levels must be increasing")
        self.instrument: Instrument | None = None
        self._rsi = RelativeStrengthIndex(
            int(config.rsi_period),
            ma_type=MovingAverageType.WILDER,
        )
        self._rsi_values: deque[float] = deque(maxlen=int(config.rsi_ma_period))
        self._previous_rsi_ma: float | None = None
        self._pending_entry_side: str | None = None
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.bar_type:
            self._advance(bar, trade=True)

    def _advance(self, bar: Bar, trade: bool) -> None:
        close = bar.close.as_double()
        self._rsi.update_raw(close)
        if not self._rsi.initialized:
            return

        rsi = float(self._rsi.value)
        self._rsi_values.append(rsi)
        if len(self._rsi_values) < int(self.config.rsi_ma_period):
            return

        rsi_ma = sum(self._rsi_values) / len(self._rsi_values)
        previous_rsi_ma = self._previous_rsi_ma
        self._previous_rsi_ma = rsi_ma
        if not trade or previous_rsi_ma is None or self.instrument is None:
            return

        side = self._position_side()
        if side is not None and not self._exit_pending:
            entry = self._avg_entry()
            if entry is None or self._loss_exit_hit(
                entry, bar.high.as_double(), bar.low.as_double(), is_long=side == "long",
            ):
                self._exit_pending = True
        if self._exit_pending:
            self._pending_entry_side = None
            if self._latch_exit(side is not None):
                return
            side = None
        if side is None and self._pending_entry_side is not None:
            pending_side = self._pending_entry_side
            self._pending_entry_side = None
            self._enter(pending_side, close)
            return
        entry_side = signal_side(
            rsi,
            rsi_ma,
            previous_rsi_ma,
            float(self.config.long_rsi_threshold),
            float(self.config.short_rsi_threshold),
        )

        if entry_side is not None and entry_side != side:
            self.cancel_all_orders(self.config.instrument_id)
            if side is not None:
                self._pending_entry_side = entry_side
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
            self._enter(entry_side, close)
            return

        if reversal_exit(
            side,
            rsi,
            float(self.config.long_exit_rsi),
            float(self.config.short_exit_rsi),
        ):
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if side is not None:
            self._replace_exit_orders(bar, side)

    def _position_side(self) -> str | None:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "long"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "short"
        return None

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

    def _avg_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _loss_exit_hit(self, entry: float, high: float, low: float, *, is_long: bool) -> bool:
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: str, price: float) -> None:
        if self._has_pending():
            return
        quantity = self._entry_quantity(price)
        if quantity is None:
            return
        order_side = OrderSide.BUY if side == "long" else OrderSide.SELL
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=order_side,
                quantity=quantity,
            )
        )

    def _entry_quantity(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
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

    def _replace_exit_orders(self, bar: Bar, side: str) -> None:
        assert self.instrument is not None
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        quantity = positions[0].quantity
        try:
            half_quantity = self.instrument.make_qty(
                quantity.as_double() * 0.5,
                round_down=True,
            )
        except ValueError:
            half_quantity = None
        prices = trailing_exit_prices(
            bar.high.as_double(),
            bar.low.as_double(),
            float(self.config.long_take_profit_1),
            float(self.config.long_take_profit_2),
            float(self.config.short_take_profit_1),
            float(self.config.short_take_profit_2),
            float(self.config.stop_loss),
        )
        self.cancel_all_orders(self.config.instrument_id)
        order_side = OrderSide.SELL if side == "long" else OrderSide.BUY
        first_key = f"{side}_take_profit_1"
        second_key = f"{side}_take_profit_2"
        stop_key = f"{side}_stop"
        if half_quantity is not None and half_quantity.as_double() > 0:
            self.submit_order(
                self.order_factory.limit(
                    instrument_id=self.config.instrument_id,
                    order_side=order_side,
                    quantity=half_quantity,
                    price=self.instrument.make_price(prices[first_key]),
                    reduce_only=True,
                )
            )
        remaining = quantity
        if half_quantity is not None:
            remaining = self.instrument.make_qty(
                quantity.as_double() - half_quantity.as_double(),
                round_down=True,
            )
        if remaining.as_double() > 0:
            self.submit_order(
                self.order_factory.limit(
                    instrument_id=self.config.instrument_id,
                    order_side=order_side,
                    quantity=remaining,
                    price=self.instrument.make_price(prices[second_key]),
                    reduce_only=True,
                )
            )
        self.submit_order(
            self.order_factory.stop_market(
                instrument_id=self.config.instrument_id,
                order_side=order_side,
                quantity=quantity,
                trigger_price=self.instrument.make_price(prices[stop_key]),
                reduce_only=True,
            )
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._rsi.reset()
        self._rsi_values.clear()
        self._previous_rsi_ma = None
        self._pending_entry_side = None
        self._exit_pending = False
