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
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema-rsi-cross-pct-bracket-flip"


class EmaRsiCrossPctBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 9
    ema_mid_length: PositiveInt = 21
    ema_trend_length: PositiveInt = 50
    rsi_length: PositiveInt = 14
    rsi_long_min: PositiveFloat = 40.0
    rsi_long_max: PositiveFloat = 70.0
    rsi_short_min: PositiveFloat = 30.0
    rsi_short_max: PositiveFloat = 60.0
    stop_loss_pct: PositiveFloat = 0.005
    take_profit_pct: PositiveFloat = 0.01
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaRsiCrossPctBracketFlip(Strategy):
    """EMA cross with RSI band filter and percent bracket exits.

    FMZ index 4193 — Multi-EMA-Crossover-with-RSI-Momentum-Adaptive-Scalping-Strategy.md.
    Long on EMA9/21 cross up with close above EMA50 and RSI in 40–70; short mirror
    with RSI in 30–60. Entry-fixed 0.5% stop and 1% take-profit from entry close.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL`` (Pine backtest header; narrative
    mentions 15m but executable uses daily).

    Managed runtime contract: one netting position. Openings are sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A reversal closes
    reduce-only first and opens the new side, arming its percent bracket, only once the
    strategy is flat with no working orders (dropped at the next bar). The existing
    percent stop/target fixed at entry is kept as the loss exit; a bracket hit cancels
    orders and latches reduce-only closes until actually flat. A position found without
    recorded bracket levels (e.g. after a restart) has them rebuilt from its average fill.
    """

    def __init__(self, config: EmaRsiCrossPctBracketFlipConfig) -> None:
        super().__init__(config)
        if config.ema_fast_length >= config.ema_mid_length:
            raise ValueError("ema_fast_length must be less than ema_mid_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.0 < config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be in (0, 1)")
        if not 0.0 < config.take_profit_pct < 1.0:
            raise ValueError("take_profit_pct must be in (0, 1)")
        self._exit_pending = False
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema_mid = ExponentialMovingAverage(int(config.ema_mid_length))
        self._ema_trend = ExponentialMovingAverage(int(config.ema_trend_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._prev_fast = 0.0
        self._prev_mid = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if not self._exit_pending and (is_long or is_short) and self._stop_price <= 0.0:
            # Restart without recorded brackets: rebuild from the actual average fill.
            average = self._average_fill()
            if average is None:
                self._exit_pending = True
            else:
                self._set_brackets(average, long=is_long)
        if not self._exit_pending and (is_long or is_short):
            if self._bracket_hit(long=is_long, high=high, low=low):
                self._clear_brackets()
                self._exit_pending = True

        long_sig, short_sig = self._advance(close, trade=True)
        if self._exit_pending:
            # No entry on the exit path, even once the latch releases.
            self._run_exit_latch(is_long, is_short)
            return
        if self._has_pending() or (not long_sig and not short_sig):
            return
        side: OrderSide | None = None
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if is_long or is_short:
            # Close the opposite side first; open only once actually flat.
            self._clear_brackets()
            self._pending_reversal = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def _set_brackets(self, price: float, *, long: bool) -> None:
        sl = float(self.config.stop_loss_pct)
        tp = float(self.config.take_profit_pct)
        if long:
            self._stop_price = price * (1.0 - sl)
            self._take_profit_price = price * (1.0 + tp)
        else:
            self._stop_price = price * (1.0 + sl)
            self._take_profit_price = price * (1.0 - tp)

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _advance(self, close: float, *, trade: bool) -> tuple[bool, bool]:
        self._ema_fast.update_raw(close)
        self._ema_mid.update_raw(close)
        self._ema_trend.update_raw(close)
        self._rsi.update_raw(close)
        long_sig = short_sig = False
        if (
            trade
            and self._ema_fast.initialized
            and self._ema_mid.initialized
            and self._ema_trend.initialized
            and self._rsi.initialized
        ):
            fast = float(self._ema_fast.value)
            mid = float(self._ema_mid.value)
            trend = float(self._ema_trend.value)
            rsi_val = float(self._rsi.value) * 100.0
            crossed_up = self._prev_fast <= self._prev_mid and fast > mid
            crossed_down = self._prev_fast >= self._prev_mid and fast < mid
            long_sig = (
                crossed_up
                and close > trend
                and rsi_val > float(self.config.rsi_long_min)
                and rsi_val < float(self.config.rsi_long_max)
            )
            short_sig = (
                crossed_down
                and close < trend
                and rsi_val > float(self.config.rsi_short_min)
                and rsi_val < float(self.config.rsi_short_max)
            )
        if self._ema_fast.initialized and self._ema_mid.initialized:
            self._prev_fast = float(self._ema_fast.value)
            self._prev_mid = float(self._ema_mid.value)
        return long_sig, short_sig

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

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

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_reversal = None
        self._enter(*pending)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
            ),
        )
        self._set_brackets(price, long=side == OrderSide.BUY)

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
        self._ema_fast.reset()
        self._ema_mid.reset()
        self._ema_trend.reset()
        self._rsi.reset()
        self._prev_fast = 0.0
        self._prev_mid = 0.0
        self._clear_brackets()
        self._exit_pending = False
        self._pending_reversal = None
