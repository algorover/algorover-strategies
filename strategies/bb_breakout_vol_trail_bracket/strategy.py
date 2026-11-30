from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b



class BbBreakoutVolTrailBracketConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 15
    bb_mult: PositiveFloat = 2.0
    vol_stdev_length: PositiveInt = 15
    vol_ma_length: PositiveInt = 15
    stop_loss_pct: PositiveFloat = 2.0
    take_profit_pct: PositiveFloat = 9.0
    trail_threshold_pct: PositiveFloat = 2.0
    trail_offset_pct: PositiveFloat = 0.5
    warmup_days: PositiveInt = 90


class BbBreakoutVolTrailBracket(Strategy):
    """BB breakout with volatility filter, band exits, and pct brackets.

    FMZ index 3365 (Bollinger-Bands-Breakout-short-term-trend-following-Strategy.md).
    Executable Pine: long on ``crossover(close, upper)`` and short on
    ``crossunder(close, lower)`` when ``stdev(close,15) > sma(stdev,15)`` (trend
    and ROC filters default off). Closes long on lower crossunder and short on upper
    crossover; also applies ``2%`` SL, ``9%`` TP, and ``2%`` / ``0.5%`` trailing
    stop. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbBreakoutVolTrailBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        bb_len = int(config.bb_length)
        self._closes: deque[float] = deque(maxlen=bb_len + 2)
        self._stdev_window: deque[float] = deque(maxlen=int(config.vol_stdev_length))
        self._stdev_history: deque[float] = deque(maxlen=int(config.vol_ma_length))
        self._prev_close: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None
        self._entry_price = 0.0
        self._sl_price = 0.0
        self._tp_price = 0.0
        self._trail_peak = 0.0
        self._trail_active = False
        self._side: str = "flat"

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
        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long or is_short:
            if self._manage_brackets_and_trail(high, low, close):
                self._reset_brackets()
                is_long = is_short = False
            elif signals["exit_long"] and is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_brackets()
                is_long = False
            elif signals["exit_short"] and is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_brackets()
                is_short = False

        if signals["long"] and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._open("long", close)
        elif signals["short"] and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._open("short", close)

    def _bands(self) -> tuple[float, float, float] | None:
        bb_len = int(self.config.bb_length)
        if len(self._closes) < bb_len:
            return None
        window = list(self._closes)[-bb_len:]
        basis = sum(window) / bb_len
        dev = sqrt(sum((v - basis) ** 2 for v in window) / bb_len)
        offset = float(self.config.bb_mult) * dev
        return basis, basis + offset, basis - offset

    def _volatility_ok(self) -> bool:
        vol_len = int(self.config.vol_stdev_length)
        if len(self._stdev_window) < vol_len:
            return False
        window = list(self._stdev_window)
        stdev = sqrt(sum((v - sum(window) / vol_len) ** 2 for v in window) / vol_len)
        self._stdev_history.append(stdev)
        if len(self._stdev_history) < int(self.config.vol_ma_length):
            return False
        avg = sum(self._stdev_history) / len(self._stdev_history)
        return stdev > avg

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_upper = self._prev_upper
        prev_lower = self._prev_lower
        self._closes.append(close)
        self._stdev_window.append(close)
        bands = self._bands()
        vol_ok = self._volatility_ok()
        long_sig = short_sig = exit_long = exit_short = False
        if bands is not None and prev_close is not None and prev_upper is not None and prev_lower is not None:
            _, upper, lower = bands
            if vol_ok:
                long_sig = crossed_over(prev_close, prev_upper, close, upper)
                short_sig = crossed_under(prev_close, prev_lower, close, lower)
            exit_long = crossed_under(prev_close, prev_lower, close, lower)
            exit_short = crossed_over(prev_close, prev_upper, close, upper)
            self._prev_upper = upper
            self._prev_lower = lower
        self._prev_close = close
        if bands is None:
            return None
        if not trade:
            return None
        return {
            "long": long_sig,
            "short": short_sig,
            "exit_long": exit_long,
            "exit_short": exit_short,
        }

    def _set_bracket(self, side: str, entry: float) -> None:
        sl_pct = float(self.config.stop_loss_pct) / 100.0
        tp_pct = float(self.config.take_profit_pct) / 100.0
        self._entry_price = entry
        self._side = side
        self._trail_peak = entry
        self._trail_active = False
        if side == "long":
            self._sl_price = entry * (1.0 - sl_pct)
            self._tp_price = entry * (1.0 + tp_pct)
        else:
            self._sl_price = entry * (1.0 + sl_pct)
            self._tp_price = entry * (1.0 - tp_pct)

    def _open(self, side: str, entry: float) -> None:
        qty = self._qty(entry)
        if qty is None:
            return
        self._set_bracket(side, entry)
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if side == "long" else OrderSide.SELL,
                quantity=qty,
            ),
        )

    def _manage_brackets_and_trail(self, high: float, low: float, close: float) -> bool:
        if self._side == "long":
            if high >= self._tp_price or low <= self._sl_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return True
            act = float(self.config.trail_threshold_pct) / 100.0
            off = float(self.config.trail_offset_pct) / 100.0
            self._trail_peak = max(self._trail_peak, high)
            if not self._trail_active and self._trail_peak >= self._entry_price * (1.0 + act):
                self._trail_active = True
            if self._trail_active and close <= self._trail_peak * (1.0 - off):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return True
        elif self._side == "short":
            if low <= self._tp_price or high >= self._sl_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return True
            act = float(self.config.trail_threshold_pct) / 100.0
            off = float(self.config.trail_offset_pct) / 100.0
            self._trail_peak = min(self._trail_peak, low)
            if not self._trail_active and self._trail_peak <= self._entry_price * (1.0 - act):
                self._trail_active = True
            if self._trail_active and close >= self._trail_peak * (1.0 + off):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return True
        return False

    def _reset_brackets(self) -> None:
        self._entry_price = 0.0
        self._sl_price = 0.0
        self._tp_price = 0.0
        self._trail_peak = 0.0
        self._trail_active = False
        self._side = "flat"

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float):
        # 开仓统一经过当前权益、已成交和预留敞口门禁；退出路径只使用实际持仓。
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug='bb-breakout-vol-trail-bracket', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-breakout-vol-trail-bracket', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._stdev_window.clear()
        self._stdev_history.clear()
        self._prev_close = None
        self._prev_upper = None
        self._prev_lower = None
        self._reset_brackets()
