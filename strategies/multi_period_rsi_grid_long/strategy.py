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
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "multi-period-rsi-grid-long"


def stop_loss_hit(side: int, avg_entry: float | None, high: float, low: float, pct: float) -> bool:
    """Percent stop from the actual average fill; a position without one fails closed.

    Compared scaled by 100 so a touch exactly at the level is not lost to float rounding.
    """
    if side == 0:
        return False
    if avg_entry is None or avg_entry <= 0.0:
        return True
    if side > 0:
        return low * 100.0 <= avg_entry * (100.0 - pct)
    return high * 100.0 >= avg_entry * (100.0 + pct)


def _bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


class MultiPeriodRsiGridLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_bar_specs: tuple[str, ...] = (
        "1-MINUTE-LAST-EXTERNAL",
        "5-MINUTE-LAST-EXTERNAL",
        "15-MINUTE-LAST-EXTERNAL",
        "30-MINUTE-LAST-EXTERNAL",
        "1-HOUR-LAST-EXTERNAL",
        "2-HOUR-LAST-EXTERNAL",
        "1-DAY-LAST-EXTERNAL",
    )
    rsi_length: PositiveInt = 14
    rsi_buy_threshold: PositiveFloat = 100.0
    take_profit_pct: PositiveFloat = 0.5
    allow_long: bool = True
    allow_short: bool = False
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MultiPeriodRsiGridLong(Strategy):
    """Seven-timeframe RSI consensus long entries with percent take-profit.

    FMZ index 4014 — 多时序RSI网格交易策略Multi-Period-RSI-Grid-Trading-Strategy.md.
    Executable Pine: all seven ``security`` RSI legs must pass the long threshold (defaults
    ``RSI < 100``); default ``Long Bot`` mode. Source ``period: 4h`` → ``4-HOUR-LAST-EXTERNAL``.
    Pine places twenty limit grid rungs — bar-only backtest uses one market entry per signal
    when flat plus average-price take-profit at ``take_profit_pct`` (grid ladder omitted).

    Changelog 2026-09-26: Strategy Refactor V3. One long position (no grid legs)
    sized by the shared managed capital-fraction decision against the Runtime
    exposure snapshot (``order_fraction`` replaces the account-balance
    ``notional_fraction``). Added ``stop_loss_pct`` loss exit from the actual
    average fill on completed signal bars; it (or a position without an average
    entry, e.g. after a restart) cancels open orders and latches reduce-only
    closes until flat with nothing pending. Nautilus RSI values are 0-1 while
    ``rsi_buy_threshold`` is on the Pine 0-100 scale; the comparison is unchanged.
    """

    def __init__(self, config: MultiPeriodRsiGridLongConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi_specs = config.rsi_bar_specs
        self._rsi_bar_types = [_bar_type(config.instrument_id, spec) for spec in self._rsi_specs]
        self._rsi_by_type = {
            bar_type: RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
            for bar_type in self._rsi_bar_types
        }
        self._take_profit_price = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        all_types = [self.signal_bar_type, *self._rsi_bar_types]
        for bar_type in all_types:
            self.request_bars(bar_type, start=start)
            self.subscribe_bars(bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type in self._rsi_by_type:
            self._rsi_by_type[data.bar_type].update_raw(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type in self._rsi_by_type:
            self._rsi_by_type[bar.bar_type].update_raw(bar.close.as_double())
            return
        if bar.bar_type != self.signal_bar_type:
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending or (is_long and self._stop_required(bar)):
            self._take_profit_price = 0.0
            self._latch_exit()
            return

        if is_long and self._take_profit_price > 0.0 and high >= self._take_profit_price:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._take_profit_price = 0.0
            is_long = False

        buy_signal = self._advance(trade=True)
        if (
            buy_signal
            and self.config.allow_long
            and not is_long
            and not self._has_pending()
        ):
            if self._enter(OrderSide.BUY, close):
                self._take_profit_price = close * (1.0 + float(self.config.take_profit_pct) / 100.0)

    def _advance(self, *, trade: bool) -> bool:
        if not all(ind.initialized for ind in self._rsi_by_type.values()):
            return False
        if not trade:
            return False
        threshold = float(self.config.rsi_buy_threshold)
        return all(float(ind.value) < threshold for ind in self._rsi_by_type.values())

    def _stop_required(self, bar: Bar) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return stop_loss_hit(
            1, avg, bar.high.as_double(), bar.low.as_double(), float(self.config.stop_loss_pct),
        )

    def _latch_exit(self) -> None:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending."""
        instrument_id = self.config.instrument_id
        self._exit_pending = True
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            reserved = snapshot.reserved_open_order_exposure
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=reserved,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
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
                "reserved_open_order_exposure": reserved,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        for bar_type in [self.signal_bar_type, *self._rsi_bar_types]:
            self.unsubscribe_bars(bar_type)

    def on_reset(self) -> None:
        for ind in self._rsi_by_type.values():
            ind.reset()
        self._take_profit_price = 0.0
        self._exit_pending = False
