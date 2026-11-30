from __future__ import annotations

from datetime import timedelta
from typing import Literal

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-dual-ema-crossover"
Side = Literal[-1, 0, 1]


def signal_direction(
    close: float,
    rsi: float,
    ema_close: float,
    ema_low: float,
    oversold_level: float,
    overbought_level: float,
) -> int:
    """Return 1 for the source long entry, -1 for its short entry, or 0."""
    if close < ema_close and close < ema_low and rsi <= oversold_level:
        return 1
    if close > ema_close and close > ema_low and rsi >= overbought_level:
        return -1
    return 0


def stop_breached(*, side: int, average_entry: float, high: float, low: float,
                  stop_loss_pct: float) -> bool:
    """Return whether a completed bar traded through the percent stop from the fill."""
    if side == 1:
        return low * 100.0 <= average_entry * (100.0 - stop_loss_pct)
    if side == -1:
        return high * 100.0 >= average_entry * (100.0 + stop_loss_pct)
    return False


class RsiDualEmaCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 14
    ema_close_period: PositiveInt = 100
    ema_low_period: PositiveInt = 20
    oversold_level: PositiveFloat = 30.0
    overbought_level: PositiveFloat = 70.0
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.000611
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0011


class RsiDualEmaCrossover(Strategy):
    """RSI and dual-EMA long/short reversal strategy translated from FMZ.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing replaces the fixed
    ``trade_size``; reversals close reduce-only first and open only once flat; an
    added ``stop_loss_pct`` from the average fill latches reduce-only closes.
    """

    def __init__(self, config: RsiDualEmaCrossoverConfig) -> None:
        super().__init__(config)
        if config.oversold_level >= config.overbought_level:
            raise ValueError("oversold_level must be less than overbought_level")
        if config.overbought_level > 100.0:
            raise ValueError("overbought_level must be less than or equal to 100")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self._rsi = RelativeStrengthIndex(int(config.rsi_period))
        self._ema_close = ExponentialMovingAverage(int(config.ema_close_period))
        self._ema_low = ExponentialMovingAverage(int(config.ema_low_period))
        self._exit_pending = False
        self._pending_reversal: Side = 0
        self._last_close: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        self._update_indicators(bar)
        self._last_close = bar.close.as_double()
        side = self._current_side()
        # Risk exit runs before indicator readiness and pending-order checks.
        if self._exit_pending:
            self._latch_exit(side)
            if self._exit_pending:
                return
            side = 0
        elif self._stop_hit(bar, side):
            self._latch_exit(side)
            return
        if not self._indicators_ready() or self._has_pending_orders():
            return
        direction = signal_direction(
            close=bar.close.as_double(),
            rsi=float(self._rsi.value),
            ema_close=float(self._ema_close.value),
            ema_low=float(self._ema_low.value),
            oversold_level=float(self.config.oversold_level),
            overbought_level=float(self.config.overbought_level),
        )
        if direction > 0 and side != 1:
            self._reverse_to(1, side)
        elif direction < 0 and side != -1:
            self._reverse_to(-1, side)

    def _update_indicators(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self._rsi.update_raw(close)
        self._ema_close.update_raw(close)
        self._ema_low.update_raw(bar.low.as_double())

    def _indicators_ready(self) -> bool:
        return self._rsi.initialized and self._ema_close.initialized and self._ema_low.initialized

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _current_side(self) -> Side:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return float(positions[0].avg_px_open) if positions else None

    def _stop_hit(self, bar: Bar, side: Side) -> bool:
        """Percent stop from the actual average fill; also covers a restarted position."""
        if side == 0:
            return False
        average_entry = self._average_entry()
        if average_entry is None:
            return True
        return stop_breached(
            side=side, average_entry=average_entry, high=bar.high.as_double(),
            low=bar.low.as_double(), stop_loss_pct=float(self.config.stop_loss_pct),
        )

    def _latch_exit(self, side: Side) -> None:
        """Cancel orders and keep closing until actually flat with nothing pending."""
        self._exit_pending = True
        self._pending_reversal = 0
        self.cancel_all_orders(self.config.instrument_id)
        if side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending_orders():
            self._exit_pending = False

    def _reverse_to(self, target: Side, side: Side) -> None:
        if side != 0:
            # Close-then-open: the replacement is sized only once the account is flat.
            self._pending_reversal = target
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._pending_reversal = 0
        self._submit_entry(target, float(self._last_close))

    def on_position_closed(self, event) -> None:
        target = self._pending_reversal
        if target == 0 or self._exit_pending or self._last_close is None:
            return
        if self._current_side() != 0 or self._has_pending_orders():
            return
        self._pending_reversal = 0
        self._submit_entry(target, self._last_close)

    def _submit_entry(self, target: Side, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
            quantity=quantity,
            reduce_only=False,
        )
        self.submit_order(order)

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
        self._pending_reversal = 0
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._rsi.reset()
        self._ema_close.reset()
        self._ema_low.reset()
        self._exit_pending = False
        self._pending_reversal = 0
        self._last_close = None
