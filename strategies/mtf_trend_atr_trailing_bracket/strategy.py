from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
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
from nautilus_trader.indicators import (
    AverageTrueRange,
    ExponentialMovingAverage,
    MovingAverageType,
    RelativeStrengthIndex,
)
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _Macd:
    def __init__(self, fast_period: int, slow_period: int, signal_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self.signal = ExponentialMovingAverage(signal_period)
        self.line = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    def update_raw(self, close: float) -> None:
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        if not self.fast.initialized or not self.slow.initialized:
            return
        self.line = float(self.fast.value) - float(self.slow.value)
        self.signal.update_raw(self.line)

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.line = 0.0


STRATEGY_SLUG = "mtf-trend-atr-trailing-bracket"


class MtfTrendAtrTrailingBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_short: PositiveInt = 9
    ema_long: PositiveInt = 21
    rsi_period: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    atr_period: PositiveInt = 14
    atr_multiplier_sl: PositiveFloat = 2.0
    atr_multiplier_tp: PositiveFloat = 2.0
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    htf_ema_enabled: bool = True
    trade_direction: str = "Both"
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfTrendAtrTrailingBracket(Strategy):
    """EMA/RSI/MACD entries with ratcheting ATR brackets.

    FMZ index 3808 (Multi-Timeframe-Trend-Dynamic-ATR-Tracking-Strategy.md).
    Pine daily chart with HTF ``D`` EMA(21) confirmation collapses to the same
    bar series here. Adaptive stop/limit ratchet with ``math.max``/``math.min``
    while in position; opposite signal closes via bracket check then flip.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Managed runtime contract (Strategy Refactor V3): opening orders go only through the
    shared capital-fraction decision with the Runtime exposure snapshot. A reversal closes
    the opposite position reduce-only first and opens only once flat with nothing pending.
    The ATR brackets are re-anchored to closes and lost on restart, so an added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    daily bar breaches the percentage from the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending; no entry on that
    path. A position without a strategy position record (for example after a restart) is
    closed.
    """

    def __init__(self, config: MtfTrendAtrTrailingBracketConfig) -> None:
        super().__init__(config)
        if config.ema_short >= config.ema_long:
            raise ValueError("ema_short must be less than ema_long")
        if config.atr_multiplier_sl < 0.1:
            raise ValueError("atr_multiplier_sl must be at least 0.1")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_bar_type = config.bar_type
        self._ema_short = ExponentialMovingAverage(int(config.ema_short))
        self._ema_long = ExponentialMovingAverage(int(config.ema_long))
        self._htf_ema = ExponentialMovingAverage(int(config.ema_long))
        self._rsi = RelativeStrengthIndex(int(config.rsi_period), ma_type=MovingAverageType.WILDER)
        self._atr = AverageTrueRange(int(config.atr_period), ma_type=MovingAverageType.WILDER)
        self._macd = _Macd(int(config.macd_fast), int(config.macd_slow), int(config.macd_signal))
        self._prev_ema_short: float | None = None
        self._prev_ema_long: float | None = None
        self._adaptive_stop: float | None = None
        self._adaptive_tp: float | None = None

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
        # A reversal that could not open before the next bar is stale; the new bar decides.
        self._deferred_entry = None
        result = self._advance(bar, trade=True)
        if self._risk_exit(bar):
            self._adaptive_stop = self._adaptive_tp = None
            return
        if result is None:
            return
        long_cond, short_cond = result
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long or is_short:
            self._update_brackets(close, is_long)
            if self._bracket_hit(high, low, is_long):
                return
            if (is_long and short_cond) or (is_short and long_cond):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._adaptive_stop = self._adaptive_tp = None
                is_long = is_short = False

        if self._has_pending():
            return

        direction = self.config.trade_direction
        if long_cond and direction in ("Both", "Long") and not is_long:
            self._reverse_to(OrderSide.BUY, close)
        elif short_cond and direction in ("Both", "Short") and not is_short:
            self._reverse_to(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._ema_short.update_raw(close)
        self._ema_long.update_raw(close)
        self._htf_ema.update_raw(close)
        self._rsi.update_raw(close)
        self._atr.update_raw(high, low, close)
        self._macd.update_raw(close)

        if not (
            self._ema_short.initialized
            and self._ema_long.initialized
            and self._rsi.initialized
            and self._atr.initialized
            and self._macd.initialized
        ):
            return None
        if self.config.htf_ema_enabled and not self._htf_ema.initialized:
            return None

        ema_short = float(self._ema_short.value)
        ema_long = float(self._ema_long.value)
        rsi_val = float(self._rsi.value)
        macd_line = self._macd.line
        signal_line = float(self._macd.signal.value)
        htf_ema = float(self._htf_ema.value)

        ema_up = False
        ema_down = False
        if self._prev_ema_short is not None and self._prev_ema_long is not None:
            ema_up = crossed_over(self._prev_ema_short, self._prev_ema_long, ema_short, ema_long)
            ema_down = crossed_under(self._prev_ema_short, self._prev_ema_long, ema_short, ema_long)
        self._prev_ema_short = ema_short
        self._prev_ema_long = ema_long

        if not trade:
            return None

        htf_long_ok = (not self.config.htf_ema_enabled) or close > htf_ema
        htf_short_ok = (not self.config.htf_ema_enabled) or close < htf_ema
        long_cond = (
            ema_up
            and rsi_val < float(self.config.rsi_overbought)
            and htf_long_ok
            and macd_line > signal_line
        )
        short_cond = (
            ema_down
            and rsi_val > float(self.config.rsi_oversold)
            and htf_short_ok
            and macd_line < signal_line
        )
        return long_cond, short_cond

    def _update_brackets(self, close: float, is_long: bool) -> None:
        atr_val = float(self._atr.value)
        sl_dist = atr_val * float(self.config.atr_multiplier_sl)
        tp_dist = atr_val * float(self.config.atr_multiplier_tp)
        if is_long:
            candidate_sl = close - sl_dist
            candidate_tp = close + tp_dist
            self._adaptive_stop = (
                candidate_sl
                if self._adaptive_stop is None
                else max(self._adaptive_stop, candidate_sl)
            )
            self._adaptive_tp = (
                candidate_tp if self._adaptive_tp is None else max(self._adaptive_tp, candidate_tp)
            )
        else:
            candidate_sl = close + sl_dist
            candidate_tp = close - tp_dist
            self._adaptive_stop = (
                candidate_sl
                if self._adaptive_stop is None
                else min(self._adaptive_stop, candidate_sl)
            )
            self._adaptive_tp = (
                candidate_tp if self._adaptive_tp is None else min(self._adaptive_tp, candidate_tp)
            )

    def _bracket_hit(self, high: float, low: float, is_long: bool) -> bool:
        if self._adaptive_stop is None or self._adaptive_tp is None:
            return False
        if is_long:
            hit = high >= self._adaptive_tp or low <= self._adaptive_stop
        else:
            hit = low <= self._adaptive_tp or high >= self._adaptive_stop
        if hit:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._adaptive_stop = self._adaptive_tp = None
            return True
        return False

    def _is_in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )

    def _risk_exit(self, bar: Bar) -> bool:
        """Run the percent stop and exit latch; True while the exit is still in progress."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, checked on a completed bar."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _reverse_to(self, side: OrderSide, price: float) -> None:
        """Open from flat, or close the opposite position first and open once flat."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            # Close reduce-only first; the new side opens only once flat with nothing pending.
            self._deferred_entry = (side, price)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        self._try_deferred_entry()

    def on_order_canceled(self, event) -> None:
        self._try_deferred_entry()

    def _try_deferred_entry(self) -> None:
        deferred = self._deferred_entry
        if deferred is None or self._exit_pending:
            return
        if self._is_in_position() or self._has_pending():
            return
        self._deferred_entry = None
        side, price = deferred
        self._enter(side, price)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        self._adaptive_stop = self._adaptive_tp = None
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


    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._ema_short.reset()
        self._ema_long.reset()
        self._htf_ema.reset()
        self._rsi.reset()
        self._atr.reset()
        self._macd.reset()
        self._prev_ema_short = None
        self._prev_ema_long = None
        self._adaptive_stop = None
        self._adaptive_tp = None
