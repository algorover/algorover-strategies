from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import floor, sqrt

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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema300-vote-stochrsi-wavetrend-long"


def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def _rma_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    return (prev * (period - 1) + value) / period


def _wma(values: list[float]) -> float:
    weights = range(1, len(values) + 1)
    return sum(v * w for v, w in zip(values, weights)) / sum(weights)


def _hma(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    half = max(1, length // 2)
    sqrt_len = max(1, int(floor(sqrt(length))))
    tail = values[-length:]
    wma_half = _wma(tail[-half:])
    wma_full = _wma(tail)
    diff = 2.0 * wma_half - wma_full
    if len(values) < sqrt_len:
        return None
    raw = [2.0 * _wma(values[-length:][-half:]) - _wma(values[-length:])]
    # HMA needs sqrt(length) WMA of (2*WMA(n/2)-WMA(n)) series
    series: list[float] = []
    for end in range(length, len(values) + 1):
        window = values[end - length : end]
        wh = _wma(window[-half:])
        wf = _wma(window)
        series.append(2.0 * wh - wf)
    if len(series) < sqrt_len:
        return None
    return _wma(series[-sqrt_len:])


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


class Ema300VoteStochrsiWavetrendLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    trend_ma_length: PositiveInt = 300
    ma_fast_length: PositiveInt = 7
    ma_slow_length: PositiveInt = 54
    stoch_rsi_length: PositiveInt = 12
    stoch_length: PositiveInt = 20
    stoch_buy_below: PositiveFloat = 61.0
    stoch_sell_above: PositiveFloat = 13.0
    wt_channel_length: PositiveInt = 9
    wt_average_length: PositiveInt = 12
    wt_buy_below: PositiveFloat = 82.0
    wt_sell_above: PositiveFloat = 15.0
    min_profit_pct: PositiveFloat = 3.6
    take_profit_pct: PositiveFloat = 11.5
    stop_loss_pct: float = -7.5
    dt_min_profit_pct: PositiveFloat = 1.0
    dt_take_profit_pct: PositiveFloat = 15.0
    dt_stop_loss_pct: float = -7.4
    only_sell_in_profit: bool = True
    use_take_profit: bool = True
    use_stop_loss: bool = True
    dt_use_take_profit: bool = False
    dt_use_stop_loss: bool = True
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Ema300VoteStochrsiWavetrendLong(Strategy):
    """Instrument-Z style unanimous vote long with trend-regime brackets.

    FMZ index 3970 (Multi-indicator-Adaptive-Trend-Trading-Strategy.md). Default Pine
    ``TradeDir=LONG`` with uptrend regime (EMA300 rising): unanimous MA position,
    StochRSI level, and WaveTrend level for entry; symmetric exit with minimum-profit
    gate, plus percent TP/SL. Downtrend regime uses MA+StochRSI only. Source ``period: 1d``.
    Review 2026-08-18: switch TP/SL/min-profit to Pine DT defaults when EMA300 not rising;
    import ``sqrt`` for HMA (NameError at runtime).

    Managed runtime contract (V3): one long position; openings are sized by the
    shared capital-fraction decision against the Runtime exposure snapshot. A
    take-profit or signal exit followed by a same-bar entry closes reduce-only first
    and re-enters only once flat with no working orders. The source percent stop
    (both regimes) is mandatory, falls back to the actual average fill when the
    entry reference is unknown, and cancels orders and latches reduce-only closes
    until actually flat with no pending orders.
    """

    def __init__(self, config: Ema300VoteStochrsiWavetrendLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not -100.0 < config.stop_loss_pct <= -0.001:
            raise ValueError("stop_loss_pct must be in (-100, -0.001]")
        if not -100.0 < config.dt_stop_loss_pct <= -0.001:
            raise ValueError("dt_stop_loss_pct must be in (-100, -0.001]")
        if not (config.use_stop_loss and config.dt_use_stop_loss):
            raise ValueError("use_stop_loss and dt_use_stop_loss must stay enabled: loss exit")
        self._exit_pending = False
        self._pending_reversal: tuple[OrderSide, float] | None = None
        hist = max(int(config.trend_ma_length), int(config.ma_slow_length)) + 5
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=hist)
        self._trend_ema: float | None = None
        self._prev_trend_ema: float | None = None
        self._rma_fast: float | None = None
        self._rsi = _WilderRsi(int(config.stoch_rsi_length))
        self._rsi_for_stoch: deque[float] = deque(maxlen=int(config.stoch_length))
        self._stoch_k_hist: deque[float] = deque(maxlen=3)
        self._stoch_k: float | None = None
        self._wt_esa: float | None = None
        self._wt_d: float | None = None
        self._wt_tci: float | None = None
        self._wt1_history: deque[float] = deque(maxlen=4)
        self._entry_price = 0.0
        self._up_trend = False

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
        close = bar.close.as_double()
        signals = self._advance(bar, trade=False)
        # A re-entry that could not open before the next bar is stale.
        self._pending_reversal = None
        if self._exit_pending:
            self._latch_exit()
            return
        if signals is None or self._has_pending():
            return
        long_entry, long_exit = signals
        is_long = self.portfolio.is_net_long(trade_id)
        closing = False
        entry = self._entry_price if self._entry_price > 0.0 else self._average_entry()
        if is_long and entry > 0.0:
            use_tp = self.config.use_take_profit if self._up_trend else self.config.dt_use_take_profit
            use_sl = self.config.use_stop_loss if self._up_trend else self.config.dt_use_stop_loss
            tp_pct = (
                float(self.config.take_profit_pct)
                if self._up_trend
                else float(self.config.dt_take_profit_pct)
            )
            sl_pct = (
                float(self.config.stop_loss_pct)
                if self._up_trend
                else float(self.config.dt_stop_loss_pct)
            )
            if use_tp and close >= entry * (1.0 + tp_pct / 100.0):
                closing = True
            elif use_sl and close <= entry * (1.0 + sl_pct / 100.0):
                self._entry_price = 0.0
                self._latch_exit()
                return

        if long_exit and is_long and not closing:
            allow_exit = True
            if self.config.only_sell_in_profit and entry > 0.0:
                min_pct = (
                    float(self.config.min_profit_pct)
                    if self._up_trend
                    else float(self.config.dt_min_profit_pct)
                )
                min_px = entry * (1.0 + min_pct / 100.0)
                allow_exit = close > min_px and close > entry
            closing = allow_exit
        if closing:
            self._entry_price = 0.0
            if long_entry:
                self._reverse(OrderSide.BUY, close)
            else:
                self.close_all_positions(trade_id, reduce_only=True)
            return
        if long_entry and not is_long:
            self._enter(OrderSide.BUY, close)

    def _average_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        for position in positions:
            return float(position.avg_px_open)
        return 0.0

    def _stoch_rsi_k(self) -> float | None:
        if not self._rsi.initialized or len(self._rsi_for_stoch) < self.config.stoch_length:
            return None
        rsi_vals = list(self._rsi_for_stoch)
        lowest = min(rsi_vals)
        highest = max(rsi_vals)
        if highest == lowest:
            return None
        raw = 100.0 * (self._rsi.value - lowest) / (highest - lowest)
        self._stoch_k_hist.append(raw)
        if not self._stoch_k_hist:
            return None
        return sum(self._stoch_k_hist) / len(self._stoch_k_hist)

    def _wave_trend(self, high: float, low: float, close: float) -> float | None:
        ap = (high + low + close) / 3.0
        n1 = int(self.config.wt_channel_length)
        n2 = int(self.config.wt_average_length)
        self._wt_esa = _ema_next(self._wt_esa, ap, n1)
        self._wt_d = _ema_next(self._wt_d, abs(ap - self._wt_esa), n1)
        if self._wt_d == 0.0:
            ci = 0.0
        else:
            ci = (ap - self._wt_esa) / (0.015 * self._wt_d)
        self._wt_tci = _ema_next(self._wt_tci, ci, n2)
        if self._wt_tci is None:
            return None
        self._wt1_history.append(self._wt_tci)
        return self._wt_tci

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._closes.append(close)
        self._prev_trend_ema = self._trend_ema
        self._trend_ema = _ema_next(self._trend_ema, close, int(self.config.trend_ma_length))
        self._rma_fast = _rma_next(self._rma_fast, close, int(self.config.ma_fast_length))
        self._rsi.update(close)
        if self._rsi.initialized:
            self._rsi_for_stoch.append(self._rsi.value)

        if self._trend_ema is None or self._prev_trend_ema is None or self._rma_fast is None:
            return None
        if len(self._closes) < int(self.config.ma_slow_length):
            return None

        hma_slow = _hma(list(self._closes), int(self.config.ma_slow_length))
        stoch_k = self._stoch_rsi_k()
        wt1 = self._wave_trend(high, low, close)
        if hma_slow is None or stoch_k is None or wt1 is None:
            return None

        up_trend = self._trend_ema > self._prev_trend_ema
        self._up_trend = up_trend
        ma_up = self._rma_fast > hma_slow
        ma_dn = self._rma_fast < hma_slow
        stoch_up = stoch_k < float(self.config.stoch_buy_below)
        stoch_dn = stoch_k > float(self.config.stoch_sell_above)
        wt_up = wt1 < float(self.config.wt_buy_below)
        wt_dn = wt1 > float(self.config.wt_sell_above)

        if up_trend:
            long_entry = ma_up and stoch_up and wt_up
            long_exit = ma_dn and stoch_dn and wt_dn
        else:
            long_entry = ma_up and stoch_up
            long_exit = ma_dn and stoch_dn

        if not trade:
            return long_entry, long_exit
        return long_entry, long_exit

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
            ),
        )
        self._entry_price = price

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._pending_reversal = None
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def on_position_closed(self, event) -> None:
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        ) or self._has_pending():
            return
        self._pending_reversal = None
        self._enter(*pending)

    def _qty(self, price: float):
        """Size an opening from the Runtime snapshot; never assume zero exposure."""
        instrument = self.instrument
        assert instrument is not None
        config = self.config
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [config.instrument_id], fallback_price=price,
            )
            decision = capital_fraction_decision(
                initial_capital=config.initial_capital,
                leverage=config.leverage,
                order_fraction=config.order_fraction,
                max_total_exposure_fraction=config.max_total_exposure_fraction,
                max_equivalent_leverage=config.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(instrument.multiplier),
                min_quantity=(
                    float(instrument.min_quantity) if instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(instrument.min_notional) if instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(config.instrument_id),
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
        self._closes.clear()
        self._trend_ema = self._prev_trend_ema = None
        self._rma_fast = None
        self._rsi_for_stoch.clear()
        self._stoch_k_hist.clear()
        self._wt1_history.clear()
        self._entry_price = 0.0
        self._up_trend = False
        self._exit_pending = False
        self._pending_reversal = None
