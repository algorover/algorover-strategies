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
from nautilus_trader.indicators import ExponentialMovingAverage, WeightedMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-wma-macd-comp-exit-long"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class EmaWmaMacdCompExitLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_period: PositiveInt = 9
    wma_period: PositiveInt = 30
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaWmaMacdCompExitLong(Strategy):
    """EMA9/WMA30 crossover long with MACD confirm and composite exits.

    FMZ index 3717 (Enhanced-EMA-WMA-Crossover-Strategy-with-Comprehensive-Exit-Conditions.md).
    Pine long on ``crossover(EMA9, WMA30)`` with ``macdLine > signalLine``; exit when two
    consecutive closes below EMA9 with at least one below WMA30, or MACD bearish cross.
    SMA200/EMA21/VWAP and point gain/loss inputs are plot-only in Pine. Source ``period: 1d``
    → ``1-DAY-LAST-EXTERNAL``. Review 2026-08-17: MACD bearish cross now detected before
    updating stored prior MACD/signal (was dead after same-bar prev overwrite).

    Managed runtime contract: one long netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. The
    source has no loss exit, so an added ``stop_loss_pct`` stop from the
    actual average fill cancels orders and latches reduce-only closes until
    actually flat with no working orders (no entry on that bar).

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, fill-based
    percent stop and exit latch.
    """

    def __init__(self, config: EmaWmaMacdCompExitLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._exit_pending = False
        self._pending_entry = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_period))
        self._wma = WeightedMovingAverage(int(config.wma_period))
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal))
        self._prev_ema: float | None = None
        self._prev_wma: float | None = None
        self._prev_macd: float | None = None
        self._prev_signal: float | None = None
        self._below_ema_count = 0
        self._below_wma_count = 0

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
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long and not self._exit_pending and self._stop_hit(
            long=True, high=bar.high.as_double(), low=bar.low.as_double(),
        ):
            self._exit_pending = True
        state = self._advance(bar, trade=True)
        if self._exit_pending:
            self._run_exit_latch()
            return
        if state is None:
            return
        ema_val, wma_val, macd_line, signal_line, buy_cross, macd_bear_cross = state
        close = bar.close.as_double()

        if is_long:
            exit1 = self._below_ema_count >= 2 and self._below_wma_count >= 1
            exit2 = macd_bear_cross
            if exit1 or exit2:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._below_ema_count = 0
                self._below_wma_count = 0
                return

        if self._has_pending():
            return

        if buy_cross and macd_line > signal_line and not is_long:
            self._enter(OrderSide.BUY, close)

    def _advance(
        self, bar: Bar, *, trade: bool
    ) -> tuple[float, float, float, float, bool, bool] | None:
        close = bar.close.as_double()
        self._ema.update_raw(close)
        self._wma.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        if not (
            self._ema.initialized
            and self._wma.initialized
            and self._macd_fast.initialized
            and self._macd_slow.initialized
        ):
            return None
        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            return None
        signal_line = float(self._macd_signal.value)
        ema_val = float(self._ema.value)
        wma_val = float(self._wma.value)
        self._below_ema_count = self._below_ema_count + 1 if close < ema_val else 0
        self._below_wma_count = self._below_wma_count + 1 if close < wma_val else 0
        buy_cross = False
        macd_bear_cross = False
        if trade and self._prev_ema is not None and self._prev_wma is not None:
            buy_cross = _crossed_over(self._prev_ema, self._prev_wma, ema_val, wma_val)
        if (
            trade
            and self._prev_macd is not None
            and self._prev_signal is not None
        ):
            macd_bear_cross = _crossed_under(
                self._prev_macd, self._prev_signal, macd_line, signal_line
            )
        self._prev_ema = ema_val
        self._prev_wma = wma_val
        self._prev_macd = macd_line
        self._prev_signal = signal_line
        if not trade:
            return None
        return ema_val, wma_val, macd_line, signal_line, buy_cross, macd_bear_cross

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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema.reset()
        self._wma.reset()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._prev_ema = None
        self._prev_wma = None
        self._prev_macd = None
        self._prev_signal = None
        self._below_ema_count = 0
        self._below_wma_count = 0
        self._exit_pending = False
