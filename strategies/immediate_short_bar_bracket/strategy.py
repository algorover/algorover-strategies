from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "immediate-short-bar-bracket"


def short_stop_hit(close: float, entry_price: float | None, stop_loss_pct: float) -> bool:
    """Source close-based short stop, compared scaled by 100; unknown entry fails closed."""
    if entry_price is None or entry_price <= 0.0:
        return True
    return close * 100.0 >= entry_price * (100.0 + stop_loss_pct)


def risk_size_multiplier(risk_per_trade_pct: float, stop_loss_pct: float, order_fraction: float) -> float:
    """Source risk / stop-distance notional fraction relative to order_fraction, bounded at 1."""
    return min(1.0, (float(risk_per_trade_pct) / float(stop_loss_pct)) / float(order_fraction))


class ImmediateShortBarBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_duration_bars: PositiveInt = 7
    price_drop_pct: PositiveFloat = 30.0
    stop_loss_pct: PositiveFloat = 5.0
    take_profit_pct: PositiveFloat = 30.0
    risk_per_trade_pct: PositiveFloat = 1.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.2
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.24


class ImmediateShortBarBracket(Strategy):
    """Immediate short entry with bar-count duration and percent exits.

    FMZ index 4973 (短线做空高流通货币对策略-Short-term-Short-Selling-Strategy-for-High-liquidity-Currency-Pairs.md).
    Executable Pine enters short on first flat bar (not conditional drop); exits after
    ``shortDuration`` bars (7 bars, not calendar days), 30% favorable move, 5% stop,
    or 30% take profit. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Managed runtime (Strategy Refactor V3): the source risk sizing (balance x
    risk_per_trade_pct / stop_loss_pct of notional, 0.2 at defaults) maps to
    ``order_fraction`` of ``initial_capital`` x ``leverage`` times the bounded
    ``strategy_size_multiplier`` min(1, (risk_per_trade_pct / stop_loss_pct) /
    order_fraction), through the shared ``capital_fraction_decision`` with the
    Runtime exposure snapshot. The close-based ``stop_loss_pct`` stop latches a
    reduce-only exit (cancel open orders, keep closing) until flat with nothing
    pending; after a restart the entry reference is rebuilt from the actual
    average fill, and an unreadable one fails closed.
    """

    def __init__(self, config: ImmediateShortBarBracketConfig) -> None:
        super().__init__(config)
        if config.risk_per_trade_pct > 100.0:
            raise ValueError("risk_per_trade_pct must be <= 100")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._bar_index = 0
        self._short_end_bar = 0
        self._entry_price = 0.0
        self._in_short = False
        self._exit_pending = False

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
        close = bar.close.as_double()
        enter_short, exit_short = self._advance(bar, trade=True)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_short and (not self._in_short or self._entry_price <= 0.0):
            # Restart without in-memory entry state: rebuild from the actual average fill.
            self._adopt_open_short()
        # Risk exit runs before the pending-order check.
        if self._exit_pending or is_long or (is_short and self._stop_required(close)):
            self._latch_risk_exit(is_short or is_long)
            return
        if self._has_pending():
            return
        if exit_short and is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._in_short = False
            self._entry_price = 0.0
            return
        if exit_short and not is_short:
            # The opening never filled (or was closed elsewhere): clear stale state.
            self._in_short = False
            self._entry_price = 0.0
            return
        if enter_short and not is_short:
            self._enter_short(close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        self._bar_index += 1
        close = bar.close.as_double()
        enter_short = False
        exit_short = False
        if trade and not self._in_short and not self.portfolio.is_net_short(self.config.instrument_id):
            enter_short = True
        if self._in_short and self._entry_price > 0.0:
            drop_level = self._entry_price * (1.0 - float(self.config.price_drop_pct) / 100.0)
            stop_level = self._entry_price * (1.0 + float(self.config.stop_loss_pct) / 100.0)
            tp_level = self._entry_price * (1.0 - float(self.config.take_profit_pct) / 100.0)
            duration_exit = self._bar_index >= self._short_end_bar
            exit_short = (
                duration_exit
                or close <= drop_level
                or close >= stop_level
                or close <= tp_level
            )
        if not trade:
            return False, False
        return enter_short, exit_short

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return float(positions[0].avg_px_open) if positions else None

    def _adopt_open_short(self) -> None:
        average = self._average_entry()
        if average is None or average <= 0.0:
            return
        self._entry_price = average
        self._in_short = True
        self._short_end_bar = self._bar_index + int(self.config.short_duration_bars)

    def _stop_required(self, close: float) -> bool:
        entry = self._entry_price if self._entry_price > 0.0 else self._average_entry()
        return short_stop_hit(close, entry, float(self.config.stop_loss_pct))

    def _latch_risk_exit(self, has_position: bool) -> None:
        """Cancel orders and keep closing until actually flat with no pending orders."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if has_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False
            self._in_short = False
            self._entry_price = 0.0

    def _enter_short(self, price: float) -> None:
        c = self.config
        qty = self._qty(
            price,
            risk_size_multiplier(c.risk_per_trade_pct, c.stop_loss_pct, c.order_fraction),
        )
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=qty,
                reduce_only=False,
            ),
        )
        self._entry_price = price
        self._short_end_bar = self._bar_index + int(self.config.short_duration_bars)
        self._in_short = True

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float, size_multiplier: float = 1.0):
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
                strategy_size_multiplier=size_multiplier,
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
                     "strategy_size_multiplier": size_multiplier,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._bar_index = 0
        self._short_end_bar = 0
        self._entry_price = 0.0
        self._in_short = False
        self._exit_pending = False
