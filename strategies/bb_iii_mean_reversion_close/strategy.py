from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt
from typing import Literal

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot

MaType = Literal["SMA", "EMA"]


class BbIiiMeanReversionCloseConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    bb_ma_type: MaType = "SMA"
    with_iii: bool = True
    iii_length: PositiveInt = 21
    time_stop: PositiveInt = 10
    warmup_days: PositiveInt = 90


class BbIiiMeanReversionClose(Strategy):
    """Bollinger lower/upper reclaim with III filter and basis/time exits.

    FMZ index 4456 (Bollinger-Band-Mean-Reversion-Strategy-with-Intraday-Intensity-Index.md).
    Pine long: ``close[1]<BBlower[1] and close>BBlower`` plus optional ``sum(i,21)>0``;
    short symmetric on upper band. Exits on basis cross, lagged ``buy[timeStop]`` /
    ``short[timeStop]``, or profit after four bars without entry signal. Source
    ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``.

    2026-08-19: time exits follow Pine ``buy[timeStop]`` / ``short[timeStop]`` (lagged
    entry booleans), not bars-since-entry counters.
    """

    def __init__(self, config: BbIiiMeanReversionCloseConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        bb_len = int(config.bb_length)
        self._closes: deque[float] = deque(maxlen=bb_len)
        self._ema = ExponentialMovingAverage(bb_len)
        self._iii_values: deque[float] = deque(maxlen=int(config.iii_length))
        self._prev_close: float | None = None
        self._prev_lower: float | None = None
        self._prev_upper: float | None = None
        signal_hist_len = max(int(config.time_stop) + 1, 4)
        self._buy_history: deque[bool] = deque(maxlen=signal_hist_len)
        self._short_history: deque[bool] = deque(maxlen=signal_hist_len)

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
        if signals is None:
            return

        buy, short, sell, cover, basis = signals
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long and sell:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if is_short and cover:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if self._has_pending():
            return

        if buy and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
        elif short and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)

    def _basis_value(self) -> float | None:
        bb_len = int(self.config.bb_length)
        if self.config.bb_ma_type == "EMA":
            if not self._ema.initialized:
                return None
            return float(self._ema.value)
        if len(self._closes) < bb_len:
            return None
        return sum(self._closes) / bb_len

    def _bands(self) -> tuple[float, float, float] | None:
        basis = self._basis_value()
        if basis is None:
            return None
        bb_len = int(self.config.bb_length)
        if self.config.bb_ma_type == "EMA":
            if len(self._closes) < bb_len:
                return None
            window = list(self._closes)[-bb_len:]
        else:
            window = list(self._closes)
        dev = sqrt(sum((v - basis) ** 2 for v in window) / bb_len)
        offset = float(self.config.bb_mult) * dev
        return basis, basis + offset, basis - offset

    def _iii_sum(self) -> float:
        return sum(self._iii_values)

    def _open_profit_positive(self, last_price: Price) -> bool:
        if self.cache is None:
            return False
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return any(position.unrealized_pnl(last_price).as_double() > 0.0 for position in positions)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool, float] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        prev_close = self._prev_close
        prev_lower = self._prev_lower
        prev_upper = self._prev_upper

        self._closes.append(close)
        self._ema.update_raw(close)
        span = high - low if high != low else 1.0
        intensity = (2.0 * close - high - low) * volume / span
        self._iii_values.append(intensity)

        bands = self._bands()
        if bands is None or prev_close is None or prev_lower is None or prev_upper is None:
            if bands is not None:
                _, upper, lower = bands
                self._prev_upper = upper
                self._prev_lower = lower
            self._prev_close = close
            return None

        basis, upper, lower = bands
        iii_ok_long = not self.config.with_iii or self._iii_sum() > 0.0
        iii_ok_short = not self.config.with_iii or self._iii_sum() < 0.0
        buy = prev_close < prev_lower and close > lower and iii_ok_long
        short_sig = prev_close > prev_upper and close < upper and iii_ok_short

        self._buy_history.append(buy)
        self._short_history.append(short_sig)

        time_stop = int(self.config.time_stop)
        buy_time_exit = (
            len(self._buy_history) > time_stop and self._buy_history[-(time_stop + 1)]
        )
        short_time_exit = (
            len(self._short_history) > time_stop and self._short_history[-(time_stop + 1)]
        )

        profit_exit_long = (
            self._open_profit_positive(bar.close)
            and len(self._buy_history) >= 4
            and not any(list(self._buy_history)[-4:])
        )
        profit_exit_short = (
            self._open_profit_positive(bar.close)
            and len(self._short_history) >= 4
            and not any(list(self._short_history)[-4:])
        )

        sell = close > basis or buy_time_exit or profit_exit_long
        cover = close < basis or short_time_exit or profit_exit_short

        self._prev_close = close
        self._prev_upper = upper
        self._prev_lower = lower
        if not trade:
            return None
        return buy, short_sig, sell, cover, basis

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
            emit_order_sizing_rejection(strategy_slug='bb-iii-mean-reversion-close', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-iii-mean-reversion-close', instrument_id=str(self.config.instrument_id),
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
        self._iii_values.clear()
        self._prev_close = None
        self._prev_lower = None
        self._prev_upper = None
        self._buy_history.clear()
        self._short_history.clear()
