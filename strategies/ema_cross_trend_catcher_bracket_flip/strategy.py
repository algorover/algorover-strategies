from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


STRATEGY_SLUG = "ema-cross-trend-catcher-bracket-flip"


class EmaCrossTrendCatcherBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 6
    ema_signal_length: PositiveInt = 12
    ema_mid_length: PositiveInt = 25
    ema_filter_length: PositiveInt = 30
    ema_short_length: PositiveInt = 55
    ema_medium_length: PositiveInt = 100
    ema_long_length: PositiveInt = 200
    long_profit_pct: PositiveFloat = 35.0
    long_stop_pct: PositiveFloat = 3.0
    short_profit_pct: PositiveFloat = 27.0
    short_stop_pct: PositiveFloat = 2.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaCrossTrendCatcherBracketFlip(Strategy):
    """TREND_CATCHER EMA cross entries with percent brackets and cross exits.

    FMZ index 5408 (趋势跟踪均线交叉策略Trend-Following-Moving-Average-Crossover-Strategy.md).
    Long on EMA55/100 golden cross with EMA12>EMA200 filter; short on EMA100/200 death cross;
    auxiliary EMA12/30 and EMA25/6 crossunder closes; percent TP/SL brackets at entry.
    Source ``period: 15m`` → ``15-MINUTE-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite entry signal closes the open position
    reduce-only first and defers the new entry until ``on_position_closed`` proves the
    account flat with no pending orders. Brackets are armed from the actual average entry
    price (``avg_px_open``) the first time the position is seen, which also rebuilds them
    after a restart; a net position without a strategy position record is closed. Bracket
    hits cancel open orders and latch reduce-only closes until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    fill-anchored brackets with restart rebuild, and exit latch.
    """

    def __init__(self, config: EmaCrossTrendCatcherBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        for name in ("long_stop_pct", "short_stop_pct", "short_profit_pct"):
            if not 0.1 <= float(getattr(config, name)) < 100:
                raise ValueError(f"{name} must be at least 0.1 and below 100")
        if config.long_profit_pct < 0.1:
            raise ValueError("long_profit_pct must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema6 = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema12 = ExponentialMovingAverage(int(config.ema_signal_length))
        self._ema25 = ExponentialMovingAverage(int(config.ema_mid_length))
        self._ema30 = ExponentialMovingAverage(int(config.ema_filter_length))
        self._ema55 = ExponentialMovingAverage(int(config.ema_short_length))
        self._ema100 = ExponentialMovingAverage(int(config.ema_medium_length))
        self._ema200 = ExponentialMovingAverage(int(config.ema_long_length))
        self._prev: dict[str, float] | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._entry_price = 0.0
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        bracket_hit = in_position and self._bracket_hit(
            long=is_long, high=bar.high.as_double(), low=bar.low.as_double(),
        )
        if self._exit_pending or bracket_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if not in_position:
            self._clear_brackets()
        if signals is None or self._has_pending():
            return
        go_long, go_short = signals["go_long"], signals["go_short"]
        if is_long and go_short or is_short and go_long:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (OrderSide.SELL if is_long else OrderSide.BUY, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if (is_long and signals["cancel_long"]) or (is_short and signals["cancel_short"]):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if in_position or go_long == go_short:
            # Same-side signals do not add; simultaneous long and short crosses are ignored.
            return
        self._enter(OrderSide.BUY if go_long else OrderSide.SELL, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_brackets()
        if self._deferred_entry is None:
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
        self._clear_brackets()
        return False

    def _snapshot(self) -> dict[str, float] | None:
        if not all(
            ema.initialized
            for ema in (
                self._ema6,
                self._ema12,
                self._ema25,
                self._ema30,
                self._ema55,
                self._ema100,
                self._ema200,
            )
        ):
            return None
        return {
            "ema6": float(self._ema6.value),
            "ema12": float(self._ema12.value),
            "ema25": float(self._ema25.value),
            "ema30": float(self._ema30.value),
            "ema55": float(self._ema55.value),
            "ema100": float(self._ema100.value),
            "ema200": float(self._ema200.value),
        }

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        for ema in (
            self._ema6,
            self._ema12,
            self._ema25,
            self._ema30,
            self._ema55,
            self._ema100,
            self._ema200,
        ):
            ema.update_raw(close)
        current = self._snapshot()
        if current is None:
            return None
        prev = self._prev
        self._prev = current
        if prev is None or not trade:
            return None
        go_long = _crossed_over(prev["ema55"], prev["ema100"], current["ema55"], current["ema100"]) and (
            current["ema12"] > current["ema200"]
        )
        go_short = _crossed_under(prev["ema100"], prev["ema200"], current["ema100"], current["ema200"])
        cancel_long = _crossed_under(prev["ema12"], prev["ema30"], current["ema12"], current["ema30"])
        cancel_short = _crossed_under(prev["ema25"], prev["ema6"], current["ema25"], current["ema6"])
        return {
            "go_long": go_long,
            "go_short": go_short,
            "cancel_long": cancel_long,
            "cancel_short": cancel_short,
        }

    def _set_brackets(self, *, long: bool, entry: float) -> None:
        self._entry_price = entry
        if long:
            tp = float(self.config.long_profit_pct) / 100.0
            sl = float(self.config.long_stop_pct) / 100.0
            self._take_profit_price = entry * (1.0 + tp)
            self._stop_price = entry * (1.0 - sl)
        else:
            tp = float(self.config.short_profit_pct) / 100.0
            sl = float(self.config.short_stop_pct) / 100.0
            self._take_profit_price = entry * (1.0 - tp)
            self._stop_price = entry * (1.0 + sl)

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        """Arm or rebuild brackets from avg_px_open and report a completed-bar touch."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        if self._stop_price <= 0.0 or self._entry_price != entry:
            # First sight of the fill, or restart without stored state: arm from avg_px_open.
            self._set_brackets(long=long, entry=entry)
        c = self.config
        if long:
            return (low * 100.0 <= entry * (100.0 - float(c.long_stop_pct))
                    or high * 100.0 >= entry * (100.0 + float(c.long_profit_pct)))
        return (high * 100.0 >= entry * (100.0 + float(c.short_stop_pct))
                or low * 100.0 <= entry * (100.0 - float(c.short_profit_pct)))

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._entry_price = 0.0

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        for ema in (
            self._ema6,
            self._ema12,
            self._ema25,
            self._ema30,
            self._ema55,
            self._ema100,
            self._ema200,
        ):
            ema.reset()
        self._prev = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
