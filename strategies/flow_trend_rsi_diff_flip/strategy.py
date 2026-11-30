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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "flow-trend-rsi-diff-flip"


def rma_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    return (prev * (period - 1) + value) / period


def pine_rsi(up_rma: float, down_rma: float) -> float:
    if down_rma == 0.0:
        return 100.0 if up_rma > 0.0 else 0.0
    if up_rma == 0.0:
        return 0.0
    return 100.0 - (100.0 / (1.0 + up_rma / down_rma))


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class FlowTrendRsiDiffFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    trend_fast_length: PositiveInt = 20
    trend_slow_length: PositiveInt = 50
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class FlowTrendRsiDiffFlip(Strategy):
    """HTF RSI difference crossover long/short flips.

    FMZ index 3499 (Liquidity-Driven-Trend-Strategy-A-Quant-Trading-Strategy-Based-on-
    Flow-Trend-Indication.md). Executable Pine pulls fast/slow Wilder RSI on ``Htf()``
    (300-minute for a 1-hour chart) and flips on ``crossover/crossunder(rsiDiff, 0)``.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. Pine ``300`` (5-hour) is not a
    Binance kline spec → HTF remapped to ``1-HOUR`` (same series as chart; multi-TF
    separation dropped).

    Managed runtime contract: one netting position. Openings are sized by the
    shared capital-fraction decision against the Runtime exposure snapshot
    (replacing implicit full-equity sizing). A flip closes reduce-only first
    and opens the new side only once the strategy is flat with no working
    orders. The added ``stop_loss_pct`` loss exit (not in the source) is
    measured from the actual average fill on completed bars; a hit cancels
    orders and latches reduce-only closes until actually flat.
    """

    def __init__(self, config: FlowTrendRsiDiffFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._prev_close: float | None = None
        self._fast_up: float | None = None
        self._fast_down: float | None = None
        self._slow_up: float | None = None
        self._slow_down: float | None = None
        self._prev_rsi_diff: float | None = None
        self._rsi_diff: float | None = None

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
        # A flip that could not open before the next bar is stale.
        self._pending_reversal = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if not self._exit_pending and (is_long or is_short) and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._exit_pending = True
        if self._exit_pending:
            self._advance(bar, trade=False)
            self._run_exit_latch(is_long, is_short)
            return
        state = self._advance(bar, trade=True)
        if state is None:
            return

        prev_diff = state["prev_diff"]
        diff = state["diff"]
        close = bar.close.as_double()

        long_sig = crossed_over(prev_diff, 0.0, diff, 0.0)
        short_sig = crossed_under(prev_diff, 0.0, diff, 0.0)
        if not long_sig and not short_sig:
            return

        if long_sig and is_short:
            self._reverse(OrderSide.BUY, close)
            return
        if short_sig and is_long:
            self._reverse(OrderSide.SELL, close)
            return
        if self._has_pending():
            return
        if long_sig and not is_long:
            self._enter(OrderSide.BUY, close)
        elif short_sig and not is_short:
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float] | None:
        close = bar.close.as_double()
        if self._prev_close is None:
            self._prev_close = close
            return None

        change = close - self._prev_close
        up = max(change, 0.0)
        down = -min(change, 0.0)
        fast = int(self.config.trend_fast_length)
        slow = int(self.config.trend_slow_length)
        self._fast_up = rma_next(self._fast_up, up, fast)
        self._fast_down = rma_next(self._fast_down, down, fast)
        self._slow_up = rma_next(self._slow_up, up, slow)
        self._slow_down = rma_next(self._slow_down, down, slow)
        self._prev_close = close

        if (
            self._fast_up is None
            or self._fast_down is None
            or self._slow_up is None
            or self._slow_down is None
        ):
            return None

        rsi_fast = pine_rsi(self._fast_up, self._fast_down)
        rsi_slow = pine_rsi(self._slow_up, self._slow_down)
        prev_diff = self._rsi_diff
        diff = rsi_fast - rsi_slow
        self._rsi_diff = diff
        if prev_diff is None:
            return None
        return {"prev_diff": prev_diff, "diff": diff}

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average fill; a missing fill price latches an exit."""
        entry = self._average_fill()
        if entry is None:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_fill(self) -> float | None:
        for position in self._open_positions():
            average = float(position.avg_px_open)
            if average > 0.0:
                return average
        return None

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_reversal = None
        self._enter(*pending)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float) -> Quantity | None:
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

    def on_stop(self) -> None:
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._prev_close = None
        self._fast_up = None
        self._fast_down = None
        self._slow_up = None
        self._slow_down = None
        self._prev_rsi_diff = None
        self._rsi_diff = None
        self._pending_reversal = None
        self._exit_pending = False
