from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-ema-stack-persistence-flip"


def stop_breached(*, side: int, average_entry: float, high: float, low: float,
                  stop_loss_pct: float) -> bool:
    """Return whether a completed bar traded stop_loss_pct against the average fill."""
    if side == 1:
        return low * 100.0 <= average_entry * (100.0 - stop_loss_pct)
    if side == -1:
        return high * 100.0 >= average_entry * (100.0 + stop_loss_pct)
    return False


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self._period = period
        self._up = 0.0
        self._down = 0.0
        self._prev: float | None = None
        self._count = 0
        self.value = 50.0
        self.initialized = False

    def update(self, src: float) -> None:
        if self._prev is None:
            self._prev = src
            return
        change = src - self._prev
        self._prev = src
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self._count += 1
        if self._count <= self._period:
            self._up += gain
            self._down += loss
            if self._count == self._period:
                self._up /= self._period
                self._down /= self._period
                self.initialized = True
                self._set_value()
            return
        self._up = (self._up * (self._period - 1) + gain) / self._period
        self._down = (self._down * (self._period - 1) + loss) / self._period
        self.initialized = True
        self._set_value()

    def _set_value(self) -> None:
        if self._down == 0.0:
            self.value = 100.0
        elif self._up == 0.0:
            self.value = 0.0
        else:
            rs = self._up / self._down
            self.value = 100.0 - 100.0 / (1.0 + rs)


class _BarsSince:
    def __init__(self) -> None:
        self._count: int | None = None

    def update(self, condition: bool) -> int | None:
        if condition:
            self._count = 0
        elif self._count is not None:
            self._count += 1
        return self._count


class RsiEmaStackPersistenceFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 3
    long_rsi_threshold: PositiveFloat = 80.0
    short_rsi_threshold: PositiveFloat = 20.0
    long_exit_rsi: PositiveFloat = 30.0
    short_exit_rsi: PositiveFloat = 70.0
    persistence_bars: PositiveInt = 2
    ema_fast_length: PositiveInt = 20
    ema_mid_length: PositiveInt = 50
    ema_slow_length: PositiveInt = 100
    ema_trend_length: PositiveInt = 200
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RsiEmaStackPersistenceFlip(Strategy):
    """RSI extremes with stacked EMA trend and persistence-gated flip entries.

    FMZ index 4294 (多重指标趋势追踪策略-Multi-Indicator-Trend-Following-Strategy.md).
    Long when RSI above threshold and EMA20>50>100>200 within persistence window;
    short on mirror stack. Close long on EMA50/200 cross plus RSI floor; close short
    on inverse. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    2026-08-19 review: match Pine if/else-if priority (entry branches before exit)
    so a stop on the same bar does not immediately re-enter.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing replaces the
    account-balance ``notional_fraction``; position flags follow the portfolio;
    reversals close reduce-only first and open only once flat; an added
    ``stop_loss_pct`` from the average fill (also covering a restarted position)
    latches reduce-only closes.
    """

    def __init__(self, config: RsiEmaStackPersistenceFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._exit_pending = False
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema20 = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema50 = ExponentialMovingAverage(int(config.ema_mid_length))
        self._ema100 = ExponentialMovingAverage(int(config.ema_slow_length))
        self._ema200 = ExponentialMovingAverage(int(config.ema_trend_length))
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._bars_since_long = _BarsSince()
        self._bars_since_short = _BarsSince()
        self._bars_since_bear_cross = _BarsSince()
        self._bars_since_bull_cross = _BarsSince()
        self._in_long = False
        self._in_short = False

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
        trade_id = self.config.instrument_id
        # Position flags follow the actual portfolio, not submitted intentions.
        self._in_long = self.portfolio.is_net_long(trade_id)
        self._in_short = self.portfolio.is_net_short(trade_id)
        signals = self._advance(bar, trade=True)
        # Risk exit runs before indicator readiness and pending-order checks.
        side = self._risk_guard(bar)
        if side is None or signals is None or self._has_pending():
            return
        enter_long, enter_short, close_long, close_short = signals
        close = bar.close.as_double()
        if enter_long and side != 1:
            self._reverse_to(OrderSide.BUY, side, close)
        elif enter_short and side != -1:
            self._reverse_to(OrderSide.SELL, side, close)
        elif close_long and side == 1:
            self.close_all_positions(trade_id, reduce_only=True)
        elif close_short and side == -1:
            self.close_all_positions(trade_id, reduce_only=True)

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _risk_guard(self, bar: Bar) -> int | None:
        """Run the exit latch and percent stop; return the side, or None while exiting."""
        side = self._current_side()
        if self._exit_pending:
            return None if self._latch_exit(side) else 0
        if side == 0:
            return 0
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or stop_breached(
            side=side, average_entry=float(positions[0].avg_px_open),
            high=bar.high.as_double(), low=bar.low.as_double(),
            stop_loss_pct=float(self.config.stop_loss_pct),
        ):
            self._latch_exit(side)
            return None
        return side

    def _latch_exit(self, side: int) -> bool:
        """Cancel orders and keep closing until flat with nothing pending; True while active."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _reverse_to(self, target: OrderSide, side: int, price: float) -> None:
        if side != 0:
            # Close-then-open: the replacement is sized only once the account is flat.
            self._pending_reversal = (target, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._pending_reversal = None
        self._enter(target, price)

    def on_position_closed(self, event) -> None:
        pending = self._pending_reversal
        self._pending_reversal = None
        if pending is None or self._exit_pending:
            return
        if self._current_side() != 0 or self._has_pending():
            return
        self._enter(*pending)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        self._ema20.update_raw(close)
        self._ema50.update_raw(close)
        self._ema100.update_raw(close)
        self._ema200.update_raw(close)
        self._rsi.update(close)
        if not all(
            x.initialized for x in (self._ema20, self._ema50, self._ema100, self._ema200)
        ) or not self._rsi.initialized:
            return None
        ema20 = float(self._ema20.value)
        ema50 = float(self._ema50.value)
        ema100 = float(self._ema100.value)
        ema200 = float(self._ema200.value)
        rsi_val = self._rsi.value
        long_signal = (
            rsi_val > float(self.config.long_rsi_threshold)
            and ema20 > ema50 > ema100 > ema200
        )
        short_signal = (
            rsi_val < float(self.config.short_rsi_threshold)
            and ema20 < ema50 < ema100 < ema200
        )
        bear_cross = ema50 < ema200
        bull_cross = ema50 > ema200
        long_since = self._bars_since_long.update(long_signal)
        short_since = self._bars_since_short.update(short_signal)
        bear_since = self._bars_since_bear_cross.update(bear_cross)
        bull_since = self._bars_since_bull_cross.update(bull_cross)
        persist = int(self.config.persistence_bars)
        long_met = long_since is not None and long_since <= persist
        short_met = short_since is not None and short_since <= persist
        long_stop = bear_since is not None and bear_since <= persist and rsi_val < float(
            self.config.long_exit_rsi
        )
        short_stop = bull_since is not None and bull_since <= persist and rsi_val > float(
            self.config.short_exit_rsi
        )
        if not trade:
            return long_met, short_met, long_stop, short_stop
        enter_long = long_met and not self._in_long
        enter_short = short_met and not self._in_short
        close_long = self._in_long and long_stop
        close_short = self._in_short and short_stop
        return enter_long, enter_short, close_long, close_short

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                reduce_only=False,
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
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._pending_reversal = None
        self._in_long = False
        self._in_short = False
