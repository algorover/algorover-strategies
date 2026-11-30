from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class _Macd:
    def __init__(self, fast_period: int, slow_period: int, signal_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self.signal = ExponentialMovingAverage(signal_period)
        self.line = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    @property
    def signal_line(self) -> float:
        return float(self.signal.value)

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


class BbEmaMacdOneShotBracketConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 150
    bb_mult: PositiveFloat = 2.0
    ema_length: PositiveInt = 34
    macd_fast: PositiveInt = 9
    macd_slow: PositiveInt = 17
    macd_signal: PositiveInt = 9
    take_profit_ticks: PositiveInt = 87636
    stop_loss_ticks: PositiveInt = 53350
    warmup_days: PositiveInt = 90


class BbEmaMacdOneShotBracket(Strategy):
    """One-shot BB/EMA/MACD stack entries with pct brackets.

    FMZ index 3366 (Bollinger-Band-Moving-Average-and-MACD-Combined-Trading-Strategy.md).
    Executable Pine: long when ``ema > basis`` and ``macd > signal`` and ``signal > 0``
    (once per cycle); short symmetrically below. Closes on opposite triple stack.
    Pine ``strategy.exit`` brackets ``87636`` / ``53350`` ticks applied at entry via
    ``price_increment`` (2026-08-14 review: prior ``ticks/100000`` pct conversion was
    wrong). Smoothing EMA on EMA is plot-only. Source ``period: 2h`` →
    ``2-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbEmaMacdOneShotBracketConfig) -> None:
        super().__init__(config)
        if config.macd_fast >= config.macd_slow:
            raise ValueError("macd_fast must be less than macd_slow")
        if config.order_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        bb_len = int(config.bb_length)
        self._closes: deque[float] = deque(maxlen=bb_len)
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._macd = _Macd(int(config.macd_fast), int(config.macd_slow), int(config.macd_signal))
        self._long_executed = False
        self._short_executed = False
        self._entry_price = 0.0
        self._tp_price = 0.0
        self._sl_price = 0.0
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
            if self._brackets_hit(high, low):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_position_flags()
                is_long = is_short = False
            elif signals["close_long"] and is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_position_flags()
                is_long = False
            elif signals["close_short"] and is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_position_flags()
                is_short = False

        if signals["long"] and not self._long_executed and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._open("long", close)
            self._long_executed = True
            self._short_executed = False
        elif signals["short"] and not self._short_executed and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._open("short", close)
            self._short_executed = True
            self._long_executed = False

    def _basis(self) -> float | None:
        bb_len = int(self.config.bb_length)
        if len(self._closes) < bb_len:
            return None
        window = list(self._closes)
        return sum(window) / bb_len

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        self._closes.append(close)
        self._ema.update_raw(close)
        self._macd.update_raw(close)
        basis = self._basis()
        if basis is None or not self._ema.initialized or not self._macd.initialized:
            return None
        ema = float(self._ema.value)
        macd = self._macd.line
        signal = self._macd.signal_line
        long_cond = ema > basis and macd > signal and signal > 0.0
        short_cond = ema < basis and macd < signal and signal < 0.0
        close_long = ema < basis and macd < signal
        close_short = ema > basis and macd > signal
        if not trade:
            return None
        return {
            "long": long_cond,
            "short": short_cond,
            "close_long": close_long,
            "close_short": close_short,
        }

    def _set_bracket(self, side: str, entry: float) -> None:
        assert self.instrument is not None
        tick = float(self.instrument.price_increment.as_double())
        tp_dist = float(self.config.take_profit_ticks) * tick
        sl_dist = float(self.config.stop_loss_ticks) * tick
        self._entry_price = entry
        self._side = side
        if side == "long":
            self._tp_price = entry + tp_dist
            self._sl_price = entry - sl_dist
        else:
            self._tp_price = entry - tp_dist
            self._sl_price = entry + sl_dist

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

    def _brackets_hit(self, high: float, low: float) -> bool:
        if self._side == "long":
            return high >= self._tp_price or low <= self._sl_price
        if self._side == "short":
            return low <= self._tp_price or high >= self._sl_price
        return False

    def _reset_position_flags(self) -> None:
        self._long_executed = False
        self._short_executed = False
        self._entry_price = 0.0
        self._tp_price = 0.0
        self._sl_price = 0.0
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
            emit_order_sizing_rejection(strategy_slug='bb-ema-macd-one-shot-bracket', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-ema-macd-one-shot-bracket', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._ema.reset()
        self._macd.reset()
        self._reset_position_flags()
