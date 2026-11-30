from __future__ import annotations

from collections import deque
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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "failure-swing-stop-hunt"


class FailureSwingStopHuntConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sr_period: PositiveInt = 84
    ema_period: PositiveInt = 120
    volatility_threshold_pct: PositiveFloat = 5.0
    tp_volatility_coefficient: PositiveFloat = 0.05
    sl_volatility_coefficient: PositiveFloat = 0.02
    stop_loss_pct: PositiveFloat = 2.0
    allow_short: bool = True
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.84
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class FailureSwingStopHunt(Strategy):
    """Countertrade a failed break of a flat support or resistance.

    Port of Heavy91 Pine v3 ``Failure Swing Strategy V1``
    (https://github.com/Heavy91/TradingView_Indicators). The source follows the
    chart timeframe and does not name one; this package runs 1-hour bars.

    Resistance is the highest high of the previous ``sr_period`` bars, support
    the lowest low, both excluding the current bar. An entry uses the previous
    bar's level, and only when that level equals the one from two bars earlier.
    A short needs the high to reach that resistance and the close to finish
    back below it. A long needs the low to reach support and the close to
    finish back above it. Volatility is the absolute distance from the bar open
    to the current EMA, divided by the EMA. Entries require that ratio to exceed
    ``volatility_threshold_pct``. When both sides trigger on one bar, the long
    entry is the later Pine order and is the one kept.

    The take-profit line is the EMA pushed further from the open by
    ``volatility * tp_volatility_coefficient``. The stop is the position average
    price widened by ``stop_loss_pct`` plus ``volatility * sl_volatility_coefficient``.
    Both are recomputed on every completed bar. Comparisons are strict, matching
    Pine. A risk exit cancels open orders and closes reduce-only, and that bar
    does not open a new side.

    Sizing uses the managed capital fraction. The source uses 100% of equity.
    A full-equity short in the 2026-07-18 to 2026-10-16 window marked to 1.08
    times equity, above the envelope cap of 1, so the preset uses
    ``order_fraction`` 0.84 of ``initial_capital`` at 1x leverage. Size does not
    compound with later equity. The source date window and 0.2% commission are
    the backtest window and the venue fee schedule.
    """

    def __init__(self, config: FailureSwingStopHuntConfig) -> None:
        super().__init__(config)
        if config.bar_type.instrument_id != config.instrument_id:
            raise ValueError("bar_type must refer to instrument_id")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_equivalent_leverage < config.leverage:
            raise ValueError("max_equivalent_leverage is below leverage")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_period))
        self._highs: deque[float] = deque(maxlen=int(config.sr_period) + 2)
        self._lows: deque[float] = deque(maxlen=int(config.sr_period) + 2)
        self._volatility = 0.0
        self._tp_line = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._consume(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred reversal belongs to the bar that produced it.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        long_sig, short_sig = self._consume(bar)
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        exit_hit = (
            in_position
            and not self._exit_pending
            and self._risk_exit(long=is_long, high=high, low=low)
        )
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if self._has_pending():
            return
        if long_sig and not is_long:
            entry = (OrderSide.BUY, close)
        elif short_sig and not is_short:
            entry = (OrderSide.SELL, close)
        else:
            return
        if in_position:
            self._deferred_entry = entry
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(*entry)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

    def _consume(self, bar: Bar) -> tuple[bool, bool]:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._ema.update_raw(close)
        ema = float(self._ema.value)
        long_sig = False
        short_sig = False
        if ema > 0.0 and open_ > 0.0 and close > 0.0:
            self._volatility = abs(open_ - ema) / ema
            sign = 1.0 if open_ > ema else -1.0 if open_ < ema else 0.0
            coefficient = float(self.config.tp_volatility_coefficient)
            self._tp_line = ema * (1.0 + self._volatility * coefficient * sign)
            levels = self._previous_levels()
            threshold = float(self.config.volatility_threshold_pct) / 100.0
            if levels is not None and self._volatility > threshold:
                resistance_prev, resistance_prev2, support_prev, support_prev2 = levels
                if (
                    resistance_prev == resistance_prev2
                    and high >= resistance_prev
                    and close < resistance_prev
                ):
                    short_sig = True
                if (
                    support_prev == support_prev2
                    and low <= support_prev
                    and close > support_prev
                ):
                    long_sig = True
                if long_sig:
                    short_sig = False
                if not self.config.allow_short:
                    short_sig = False
        else:
            self._volatility = 0.0
            self._tp_line = 0.0
        self._highs.append(high)
        self._lows.append(low)
        return long_sig, short_sig

    def _previous_levels(self) -> tuple[float, float, float, float] | None:
        period = int(self.config.sr_period)
        if len(self._highs) < period + 2:
            return None
        highs = list(self._highs)
        lows = list(self._lows)
        resistance_prev = max(highs[-(period + 1) : -1])
        resistance_prev2 = max(highs[-(period + 2) : -2])
        support_prev = min(lows[-(period + 1) : -1])
        support_prev2 = min(lows[-(period + 2) : -2])
        return resistance_prev, resistance_prev2, support_prev, support_prev2

    def _risk_exit(self, *, long: bool, high: float, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions or float(positions[0].avg_px_open) <= 0.0:
            return True
        average = float(positions[0].avg_px_open)
        sl = float(self.config.stop_loss_pct) / 100.0
        widen = self._volatility * float(self.config.sl_volatility_coefficient)
        if long:
            stop = average * (1.0 - sl - widen)
            take_profit = self._tp_line > 0.0 and high > self._tp_line
            return low < stop or take_profit
        stop = average * (1.0 + sl + widen)
        take_profit = self._tp_line > 0.0 and low < self._tp_line
        return high > stop or take_profit

    def _latch_exit(self, in_position: bool) -> bool:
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self._volatility = 0.0
        self._tp_line = 0.0
        self._highs.clear()
        self._lows.clear()
        self._ema.reset()
