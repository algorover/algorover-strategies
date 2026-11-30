from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


class BullBearVolMaRocBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType

    initial_capital: float = 100000.0
    leverage: float = 1.0
    ma_length: PositiveInt = 18
    roc_length: PositiveInt = 36
    roc_change_pct: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 2.0
    take_profit_pct: PositiveFloat = 900.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 90


class BullBearVolMaRocBracket(Strategy):
    """Bull/bear volume MA crossover with ROC filter and percent brackets.

    FMZ index 3412 (基于成交量比率的趋势策略Trend-Following-Strategy-Based-on-Volume-Ratio.md).
    Entries follow Pine ``strategy.entry(..., when=long/short)`` sticky bull/bear volume
    stance while ROC filter active; crossover timestamps only gate bracket stops via
    ``in_long_signal`` / ``in_short_signal``. Source ``period: 3h`` remapped to
    ``1-HOUR-LAST-EXTERNAL`` (Binance has no 3h); ``ma_length`` 6→18 and
    ``roc_length`` 12→36 by TF ratio 3:1. ``notional_fraction`` replaces
    percent-of-equity sizing; Pine 900% take-profit kept literal.
    Review 2026-08-14: entry on sticky ``long``/``short``, not crossover paint signals.
    """

    def __init__(self, config: BullBearVolMaRocBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._bull_ma = SimpleMovingAverage(int(config.ma_length))
        self._bear_ma = SimpleMovingAverage(int(config.ma_length))
        roc_ema = max(1, int(config.roc_length) // 2)
        self._roc_ema = ExponentialMovingAverage(roc_ema)
        self._closes: deque[float] = deque(maxlen=int(config.roc_length) + 5)
        self._last_long_time = 0.0
        self._last_short_time = 0.0
        self._last_long_signal_time = 0.0
        self._last_short_signal_time = 0.0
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        state = self._advance(bar, trade=True)
        if self._has_pending():
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if state is None:
            return
        long_cond, short_cond, in_long_signal, in_short_signal = state

        if is_long and in_long_signal:
            self._refresh_brackets()
            stop_hit = self._stop_price > 0.0 and low <= self._stop_price
            tp_hit = self._take_profit_price > 0.0 and high >= self._take_profit_price
            if stop_hit or tp_hit:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._stop_price = self._take_profit_price = 0.0
                is_long = False
        elif is_short and in_short_signal:
            self._refresh_brackets()
            stop_hit = self._stop_price > 0.0 and high >= self._stop_price
            tp_hit = self._take_profit_price > 0.0 and low <= self._take_profit_price
            if stop_hit or tp_hit:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._stop_price = self._take_profit_price = 0.0
                is_short = False

        if long_cond and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
            if in_long_signal:
                self._set_long_brackets()
        elif short_cond and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)
            if in_short_signal:
                self._set_short_brackets()

    def _advance(
        self, bar: Bar, *, trade: bool
    ) -> tuple[bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        volume = bar.volume.as_double()
        bull = volume if close > open_ else 0.0
        bear = volume if open_ > close else 0.0
        self._bull_ma.update_raw(bull)
        self._bear_ma.update_raw(bear)
        self._closes.append(close)

        roc_len = int(self.config.roc_length)
        if len(self._closes) <= roc_len:
            return None
        old_close = self._closes[-roc_len - 1]
        if old_close == 0.0:
            return None
        roc = 100.0 * (close - old_close) / old_close
        self._roc_ema.update_raw(roc)

        if not self._bull_ma.initialized or not self._bear_ma.initialized or not self._roc_ema.initialized:
            return None

        bull_val = float(self._bull_ma.value)
        bear_val = float(self._bear_ma.value)
        emaroc = float(self._roc_ema.value)
        half_change = float(self.config.roc_change_pct) / 2.0
        moving = emaroc > half_change or emaroc < -half_change
        long_cond = bull_val > bear_val and moving
        short_cond = bull_val < bear_val and moving

        bar_time = float(bar.ts_event)
        prev_last_long = self._last_long_time
        prev_last_short = self._last_short_time
        if long_cond:
            self._last_long_time = bar_time
        if short_cond:
            self._last_short_time = bar_time

        long_signal = crossed_over(
            prev_last_long,
            prev_last_short,
            self._last_long_time,
            self._last_short_time,
        )
        short_signal = crossed_over(
            prev_last_short,
            prev_last_long,
            self._last_short_time,
            self._last_long_time,
        )
        if long_signal:
            self._last_long_signal_time = bar_time
        if short_signal:
            self._last_short_signal_time = bar_time

        in_long_signal = self._last_long_signal_time > self._last_short_signal_time
        in_short_signal = self._last_short_signal_time > self._last_long_signal_time

        if not trade:
            return None

        return long_cond, short_cond, in_long_signal, in_short_signal

    def _avg_entry(self) -> float | None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _set_long_brackets(self) -> None:
        avg = self._avg_entry()
        if avg is None or avg <= 0.0:
            return
        sl = float(self.config.stop_loss_pct) / 100.0
        tp = float(self.config.take_profit_pct) / 100.0
        self._stop_price = avg * (1.0 - sl)
        self._take_profit_price = avg * (1.0 + tp)

    def _set_short_brackets(self) -> None:
        avg = self._avg_entry()
        if avg is None or avg <= 0.0:
            return
        sl = float(self.config.stop_loss_pct) / 100.0
        tp = float(self.config.take_profit_pct) / 100.0
        self._stop_price = avg * (1.0 + sl)
        self._take_profit_price = avg * (1.0 - tp)

    def _refresh_brackets(self) -> None:
        if self.portfolio.is_net_long(self.config.instrument_id):
            self._set_long_brackets()
        elif self.portfolio.is_net_short(self.config.instrument_id):
            self._set_short_brackets()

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
                strategy_slug="bull-bear-vol-ma-roc-bracket", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bull-bear-vol-ma-roc-bracket", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._bull_ma.reset()
        self._bear_ma.reset()
        self._roc_ema.reset()
        self._closes.clear()
        self._last_long_time = 0.0
        self._last_short_time = 0.0
        self._last_long_signal_time = 0.0
        self._last_short_signal_time = 0.0
        self._stop_price = self._take_profit_price = 0.0

        return True
