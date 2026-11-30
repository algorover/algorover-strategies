from __future__ import annotations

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


STRATEGY_SLUG = "rsi-threshold-bracket-flip"


class RsiThresholdBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    oversold: float = 30.0
    overbought: float = 70.0
    long_stop_loss_pct: PositiveFloat = 50.0
    long_take_profit_pct: PositiveFloat = 50.0
    short_stop_loss_pct: PositiveFloat = 50.0
    short_take_profit_pct: PositiveFloat = 50.0
    enable_long: bool = True
    enable_short: bool = True
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.4


class RsiThresholdBracketFlip(Strategy):
    """Sticky RSI oversold/overbought entries with percent bracket and flip close.

    FMZ index 3517 (The-RSI-breakout-strategy-is-a-quantitative-trading-strategy.md).
    Long when ``rsi < 30``; short when ``rsi > 70``; ``strategy.exit`` percent SL/TP;
    opposite threshold may flip via entry on the same bar. Pine date-range filter omitted.
    Source ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``.
    2026-08-14 review: bracket exit returns early; signal flip falls through to entry.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The source percent stop-loss (from the actual average
    entry price) now latches: cancel open orders and keep closing reduce-only until flat
    with nothing pending; a net position without a strategy position record is closed the
    same way. An opposite signal closes the open side reduce-only first and defers the new
    entry until ``on_position_closed`` proves the account flat with no pending orders.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop exit latch and
    close-then-open flip.
    """

    def __init__(self, config: RsiThresholdBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        for name in ("long_stop_loss_pct", "short_stop_loss_pct"):
            if not 0.1 <= float(getattr(config, name)) < 100:
                raise ValueError(f"{name} must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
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
            self._advance(data.close.as_double(), trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar.close.as_double(), trade=True)
        if signals is None:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        if in_position and not self._exit_pending:
            avg = self._avg_px()
            if avg is None:
                # Net position without a strategy position record: exit rather than hold.
                self._exit_pending = True
            elif is_long:
                stop_pct = float(self.config.long_stop_loss_pct)
                take = avg * (1.0 + float(self.config.long_take_profit_pct) / 100.0)
                if close * 100.0 <= avg * (100.0 - stop_pct):
                    self._exit_pending = True
                elif close >= take:
                    self.close_all_positions(iid, reduce_only=True)
                    return
            else:
                stop_pct = float(self.config.short_stop_loss_pct)
                take = avg * (1.0 - float(self.config.short_take_profit_pct) / 100.0)
                if close * 100.0 >= avg * (100.0 + stop_pct):
                    self._exit_pending = True
                elif close <= take:
                    self.close_all_positions(iid, reduce_only=True)
                    return
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return
        side = None
        if self.config.enable_long and signals["buy"] and not is_long:
            side = OrderSide.BUY
        elif self.config.enable_short and signals["sell"] and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        self._enter(side, close)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, close: float, *, trade: bool) -> dict[str, bool] | None:
        self._rsi.update_raw(close)
        if not self._rsi.initialized:
            return None
        rsi = float(self._rsi.value)
        buy = rsi < float(self.config.oversold)
        sell = rsi > float(self.config.overbought)
        if not trade:
            return None
        return {"buy": buy, "sell": sell}

    def _avg_px(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        avg = float(positions[0].avg_px_open)
        return avg if avg > 0.0 else None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )

    def _qty(self, price: float):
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._rsi.reset()
        self._exit_pending = False
        self._deferred_entry = None
