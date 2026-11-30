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
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "fibonacci-ma-input-asymmetric-flip"


def _ohlc4(bar: Bar) -> float:
    return (
        bar.open.as_double()
        + bar.high.as_double()
        + bar.low.as_double()
        + bar.close.as_double()
    ) / 4.0


class FibonacciMaInputAsymmetricFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    long_length: PositiveInt = 34
    long_cross_length: PositiveInt = 144
    short_length: PositiveInt = 55
    short_cross_length: PositiveInt = 144
    long_use_ema: bool = True
    long_cross_use_ema: bool = True
    short_use_ema: bool = True
    short_cross_use_ema: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 250


class FibonacciMaInputAsymmetricFlip(Strategy):
    """Asymmetric Fibonacci MA crossover long and crossunder short.

    FMZ index 5787 (Fibonacci-Moving-Averages-Input-Strategy.md). Long on
    ``crossover(ema(34), ema(144))``; short on ``crossunder(sma(55), sma(144))``
    on ``ohlc4``. Plot-only Fibonacci MA grid omitted. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.

    Managed runtime contract: one position sized by the shared capital-fraction
    decision against the Runtime exposure snapshot (replacing the legacy
    ``notional_fraction``). A reversal closes the old side reduce-only first and
    opens the new side only once flat with no working orders. The source has no
    price stop, so a ``stop_loss_pct`` stop from the actual average fill is
    checked on completed bars; it cancels orders and latches reduce-only closes
    until actually flat.
    """

    def __init__(self, config: FibonacciMaInputAsymmetricFlipConfig) -> None:
        super().__init__(config)
        if config.long_length >= config.long_cross_length:
            raise ValueError("long_length must be less than long_cross_length")
        if config.short_length >= config.short_cross_length:
            raise ValueError("short_length must be less than short_cross_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._long_fast = self._make_ma(config.long_use_ema, config.long_length)
        self._long_slow = self._make_ma(config.long_cross_use_ema, config.long_cross_length)
        self._short_fast = self._make_ma(config.short_use_ema, config.short_length)
        self._short_slow = self._make_ma(config.short_cross_use_ema, config.short_cross_length)
        self._prev_long_fast: float | None = None
        self._prev_long_slow: float | None = None
        self._prev_short_fast: float | None = None
        self._prev_short_slow: float | None = None

    @staticmethod
    def _make_ma(use_ema: bool, length: int):
        if use_ema:
            return ExponentialMovingAverage(length)
        return SimpleMovingAverage(length)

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
        long_sig, short_sig = self._advance(bar, trade=True)
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        loss_stop = (is_long or is_short) and self._loss_stop_hit(
            long=is_long, high=bar.high.as_double(), low=bar.low.as_double(),
        )
        if self._exit_pending or loss_stop:
            self._run_exit_latch(is_long, is_short)
            return
        if self._has_pending() or (not long_sig and not short_sig):
            return
        close = bar.close.as_double()
        if long_sig and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif short_sig and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        source = _ohlc4(bar)
        prev_lf = self._prev_long_fast
        prev_ls = self._prev_long_slow
        prev_sf = self._prev_short_fast
        prev_ss = self._prev_short_slow

        self._long_fast.update_raw(source)
        self._long_slow.update_raw(source)
        self._short_fast.update_raw(source)
        self._short_slow.update_raw(source)

        long_sig = short_sig = False
        ready = (
            self._long_fast.initialized
            and self._long_slow.initialized
            and self._short_fast.initialized
            and self._short_slow.initialized
        )
        if trade and ready:
            lf = float(self._long_fast.value)
            ls = float(self._long_slow.value)
            sf = float(self._short_fast.value)
            ss = float(self._short_slow.value)
            if prev_lf is not None and prev_ls is not None:
                long_sig = prev_lf <= prev_ls and lf > ls
            if prev_sf is not None and prev_ss is not None:
                short_sig = prev_sf >= prev_ss and sf < ss
        if ready:
            self._prev_long_fast = float(self._long_fast.value)
            self._prev_long_slow = float(self._long_slow.value)
            self._prev_short_fast = float(self._short_fast.value)
            self._prev_short_slow = float(self._short_slow.value)
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    # ------------------------------------------------------------ risk exits

    def _average_fill(self) -> float:
        return max((float(p.avg_px_open) for p in self._open_positions()), default=0.0)

    def _loss_stop_hit(self, *, long: bool, high: float, low: float) -> bool:
        """Percent stop from the actual average fill; fails closed without a fill price."""
        average = self._average_fill()
        if average <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if long:
            return low * 100.0 <= average * (100.0 - pct)
        return high * 100.0 >= average * (100.0 + pct)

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

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    # --------------------------------------------------------------- openings

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the current position reduce-only; open only after flat with no orders."""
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
        self._long_fast.reset()
        self._long_slow.reset()
        self._short_fast.reset()
        self._short_slow.reset()
        self._prev_long_fast = None
        self._prev_long_slow = None
        self._prev_short_fast = None
        self._prev_short_slow = None
        self._pending_reversal = None
        self._exit_pending = False
