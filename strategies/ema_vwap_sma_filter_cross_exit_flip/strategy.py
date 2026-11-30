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
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-vwap-sma-filter-cross-exit-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class EmaVwapSmaFilterCrossExitFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    entry_ema_short: PositiveInt = 17
    entry_ema_long: PositiveInt = 31
    exit_ema_short: PositiveInt = 8
    exit_ema_long: PositiveInt = 9
    filter_sma_length: PositiveInt = 69
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaVwapSmaFilterCrossExitFlip(Strategy):
    """EMA entry cross with VWAP/SMA filter and fast EMA exit cross.

    FMZ index 4222 (多重均线过滤趋势交叉量化交易策略-Multi-Moving-Average-Trend-Filter-Crossover-Quantitative-Trading-Strategy.md).
    Long on ``crossover(ema17, ema31)`` with ``close > vwap`` and ``close > sma69``; short mirror.
    Exit long on ``crossunder(ema8, ema9)`` when no short entry; exit short on ``crossover(ema8, ema9)``
    when no long entry. Reversal closes opposite leg before new entry. VWAP uses cumulative ``hlc3``.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. Position
    state is read from the portfolio. The source has no loss exit, so an added
    ``stop_loss_pct`` stop from the actual average fill cancels orders and
    latches reduce-only closes until actually flat with no working orders (no
    entry on that bar). A reversal closes reduce-only first and opens only once
    flat with no working orders.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, fill-based
    percent stop, exit latch and close-then-open reversals.
    """

    def __init__(self, config: EmaVwapSmaFilterCrossExitFlipConfig) -> None:
        super().__init__(config)
        if config.entry_ema_short >= config.entry_ema_long:
            raise ValueError("entry_ema_short must be less than entry_ema_long")
        if config.exit_ema_short >= config.exit_ema_long:
            raise ValueError("exit_ema_short must be less than exit_ema_long")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._exit_pending = False
        self._pending_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_entry_short = ExponentialMovingAverage(int(config.entry_ema_short))
        self._ema_entry_long = ExponentialMovingAverage(int(config.entry_ema_long))
        self._ema_exit_short = ExponentialMovingAverage(int(config.exit_ema_short))
        self._ema_exit_long = ExponentialMovingAverage(int(config.exit_ema_long))
        self._sma_filter = SimpleMovingAverage(int(config.filter_sma_length))
        self._cum_pv = 0.0
        self._cum_vol = 0.0
        self._prev_entry_short: float | None = None
        self._prev_entry_long: float | None = None
        self._prev_exit_short: float | None = None
        self._prev_exit_long: float | None = None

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
        # A reversal that could not open before this bar is stale; the new bar decides.
        self._pending_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if (is_long or is_short) and not self._exit_pending and self._stop_hit(
            long=is_long, high=bar.high.as_double(), low=bar.low.as_double(),
        ):
            self._exit_pending = True

        state = self._advance(bar, trade=True)
        if self._exit_pending:
            self._run_exit_latch()
            return
        if state is None or self._has_pending():
            return
        if state["long_entry"] and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
            return
        if state["short_entry"] and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)
            return
        if is_long and state["long_exit"] and not state["short_entry"]:
            self.close_all_positions(trade_id, reduce_only=True)
        elif is_short and state["short_exit"] and not state["long_entry"]:
            self.close_all_positions(trade_id, reduce_only=True)

    def _update_vwap(self, bar: Bar) -> float | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        hlc3 = (high + low + close) / 3.0
        volume = bar.volume.as_double()
        if volume <= 0.0:
            return None
        self._cum_pv += hlc3 * volume
        self._cum_vol += volume
        return self._cum_pv / self._cum_vol

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        vwap = self._update_vwap(bar)
        self._ema_entry_short.update_raw(close)
        self._ema_entry_long.update_raw(close)
        self._ema_exit_short.update_raw(close)
        self._ema_exit_long.update_raw(close)
        self._sma_filter.update_raw(close)
        if vwap is None or not all(
            x.initialized
            for x in (
                self._ema_entry_short,
                self._ema_entry_long,
                self._ema_exit_short,
                self._ema_exit_long,
                self._sma_filter,
            )
        ):
            return None
        entry_short = float(self._ema_entry_short.value)
        entry_long = float(self._ema_entry_long.value)
        exit_short = float(self._ema_exit_short.value)
        exit_long = float(self._ema_exit_long.value)
        sma_val = float(self._sma_filter.value)
        prev_es = self._prev_entry_short
        prev_el = self._prev_entry_long
        prev_xs = self._prev_exit_short
        prev_xl = self._prev_exit_long
        self._prev_entry_short = entry_short
        self._prev_entry_long = entry_long
        self._prev_exit_short = exit_short
        self._prev_exit_long = exit_long
        long_entry = short_entry = long_exit = short_exit = False
        if trade and prev_es is not None and prev_el is not None and prev_xs is not None and prev_xl is not None:
            long_entry = (
                _crossed_over(prev_es, prev_el, entry_short, entry_long)
                and close > vwap
                and close > sma_val
            )
            short_entry = (
                _crossed_under(prev_es, prev_el, entry_short, entry_long)
                and close < vwap
                and close < sma_val
            )
            long_exit = _crossed_under(prev_xs, prev_xl, exit_short, exit_long)
            short_exit = _crossed_over(prev_xs, prev_xl, exit_short, exit_long)
        if not trade:
            return None
        return {
            "long_entry": long_entry,
            "short_entry": short_entry,
            "long_exit": long_exit,
            "short_exit": short_exit,
        }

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

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)) + list(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _stop_hit(self, *, long: bool, high: float, low: float) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        positions = self._open_positions()
        # No strategy position record or fill price (e.g. after restart): exit, never hold blind.
        avg = float(positions[0].avg_px_open) if positions else 0.0
        if avg <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if long:
            return low * 100.0 <= avg * (100.0 - pct)
        return high * 100.0 >= avg * (100.0 + pct)

    def _run_exit_latch(self) -> None:
        """Cancel orders and keep closing reduce-only until actually flat with no orders."""
        instrument_id = self.config.instrument_id
        self._pending_entry = None
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._open_orders():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        self._try_pending_entry()

    def on_order_canceled(self, event) -> None:
        self._try_pending_entry()

    def _try_pending_entry(self) -> None:
        """Open a deferred reversal only once flat with no working orders."""
        pending = self._pending_entry
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._open_orders():
            return
        self._pending_entry = None
        side, price = pending
        self._enter(side, price)

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_stop(self) -> None:
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema_entry_short.reset()
        self._ema_entry_long.reset()
        self._ema_exit_short.reset()
        self._ema_exit_long.reset()
        self._sma_filter.reset()
        self._cum_pv = 0.0
        self._cum_vol = 0.0
        self._prev_entry_short = None
        self._prev_entry_long = None
        self._prev_exit_short = None
        self._prev_exit_long = None
        self._exit_pending = False
        self._pending_entry = None
