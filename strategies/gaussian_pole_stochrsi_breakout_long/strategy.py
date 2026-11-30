from __future__ import annotations

import math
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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "gaussian-pole-stochrsi-breakout-long"


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _m_coeff(level: int, order: int) -> int:
    table = {
        2: {9: 36, 8: 28, 7: 21, 6: 15, 5: 10, 4: 6, 3: 3, 2: 1},
        3: {9: 84, 8: 56, 7: 35, 6: 20, 5: 10, 4: 4, 3: 1},
        4: {9: 126, 8: 70, 7: 35, 6: 15, 5: 5, 4: 1},
        5: {9: 126, 8: 56, 7: 21, 6: 6, 5: 1},
        6: {9: 84, 8: 28, 7: 7, 6: 1},
        7: {9: 36, 8: 8, 7: 1},
        8: {9: 9, 8: 1},
        9: {9: 1},
    }
    return table.get(level, {}).get(order, 0)


def _filt9x(a: float, s: float, order: int, history: deque[float]) -> float:
    x = 1.0 - a

    def prev(n: int) -> float:
        if n <= 0 or n > len(history):
            return 0.0
        return history[n - 1]

    f = math.pow(a, order) * s + order * x * prev(1)
    if order >= 2:
        f -= _m_coeff(2, order) * math.pow(x, 2) * prev(2)
    if order >= 3:
        f += _m_coeff(3, order) * math.pow(x, 3) * prev(3)
    if order >= 4:
        f -= _m_coeff(4, order) * math.pow(x, 4) * prev(4)
    if order >= 5:
        f += _m_coeff(5, order) * math.pow(x, 5) * prev(5)
    if order >= 6:
        f -= _m_coeff(6, order) * math.pow(x, 6) * prev(6)
    if order >= 7:
        f += _m_coeff(7, order) * math.pow(x, 7) * prev(7)
    if order >= 8:
        f -= _m_coeff(8, order) * math.pow(x, 8) * prev(8)
    if order == 9:
        f += _m_coeff(9, order) * math.pow(x, 9) * prev(9)
    return f


class _PoleFilter:
    def __init__(self) -> None:
        self._histories: dict[int, deque[float]] = {i: deque(maxlen=10) for i in range(1, 10)}

    def pole(self, alpha: float, src: float, poles: int) -> tuple[float, float]:
        values: dict[int, float] = {}
        for i in range(1, poles + 1):
            values[i] = _filt9x(alpha, src, i, self._histories[i])
            self._histories[i].appendleft(values[i])
        main = values[poles]
        first = values[1]
        return main, first

    def reset(self) -> None:
        for hist in self._histories.values():
            hist.clear()


class _WilderRsi:
    def __init__(self, length: int) -> None:
        self.length = length
        self._prev_close: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        self._avg_gain: float | None = None
        self._avg_loss: float | None = None

    def update(self, close: float) -> float | None:
        if self._prev_close is None:
            self._prev_close = close
            return None
        change = close - self._prev_close
        self._prev_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._avg_gain is None or self._avg_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self.length:
                return None
            self._avg_gain = sum(self._seed_gains) / self.length
            self._avg_loss = sum(self._seed_losses) / self.length
        else:
            weight = self.length - 1
            self._avg_gain = (self._avg_gain * weight + gain) / self.length
            self._avg_loss = (self._avg_loss * weight + loss) / self.length
        if self._avg_loss == 0.0:
            return 100.0
        if self._avg_gain == 0.0:
            return 0.0
        rs = self._avg_gain / self._avg_loss
        return 100.0 - 100.0 / (1.0 + rs)

    def reset(self) -> None:
        self._prev_close = None
        self._seed_gains.clear()
        self._seed_losses.clear()
        self._avg_gain = None
        self._avg_loss = None


class GaussianPoleStochrsiBreakoutLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    poles: PositiveInt = 4
    sampling_period: PositiveInt = 144
    tr_mult: PositiveFloat = 1.414
    reduced_lag: bool = False
    fast_response: bool = False
    rsi_length: PositiveInt = 14
    stoch_length: PositiveInt = 14
    smooth_k: PositiveInt = 3
    smooth_d: PositiveInt = 3
    stoch_high: PositiveFloat = 80.0
    stoch_low: PositiveFloat = 20.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.39


class GaussianPoleStochrsiBreakoutLong(Strategy):
    """Multi-pole Gaussian TR channel breakout with StochRSI extreme filter.

    FMZ index 3710 (Multi-Indicator-Adaptive-Trading-Strategy-Based-on-Gaussian-Channel-and-Stochastic-RSI.md).
    Executable Pine: rising ``finalFilter``, ``close > hband``, and StochRSI ``k > 80 or k < 20``;
    exit on ``crossunder(close, hband)``. Multi-pole Gaussian filter on HLC3 and TR. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a completed bar low breaches the percentage below the actual
    average entry price (read from the cache every bar, so it also covers a restart), then
    latches (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit and
    exit latch.
    """

    def __init__(self, config: GaussianPoleStochrsiBreakoutLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not 1 <= config.poles <= 9:
            raise ValueError("poles must be between 1 and 9")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        poles = int(config.poles)
        period = int(config.sampling_period)
        beta = (1.0 - math.cos(4.0 * math.asin(1.0) / period)) / (math.pow(1.414, 2.0 / poles) - 1.0)
        self._alpha = -beta + math.sqrt(beta * beta + 2.0 * beta)
        self._src_filter = _PoleFilter()
        self._tr_filter = _PoleFilter()
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._rsi_hist: deque[float] = deque(maxlen=int(config.stoch_length))
        self._raw_k_hist: deque[float] = deque(maxlen=int(config.smooth_k))
        self._prev_bar_close: float | None = None
        self._prev_final_filter: float | None = None
        self._prev_close: float | None = None
        self._prev_hband: float | None = None
        self._exit_pending = False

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
        pending = self._has_pending()
        signals = None if pending else self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        stop_hit = is_long and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit():
                return
            is_long = False
        if pending or signals is None:
            return
        close = bar.close.as_double()
        if signals["exit"] and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
        if signals["entry"] and not is_long:
            self._enter(close)

    def _stoch_k(self, close: float) -> float | None:
        rsi_val = self._rsi.update(close)
        if rsi_val is None:
            return None
        self._rsi_hist.append(rsi_val)
        if len(self._rsi_hist) < int(self.config.stoch_length):
            return None
        window = list(self._rsi_hist)
        lo, hi = min(window), max(window)
        stoch = 50.0 if hi <= lo else 100.0 * (window[-1] - lo) / (hi - lo)
        self._raw_k_hist.append(stoch)
        if len(self._raw_k_hist) < int(self.config.smooth_k):
            return None
        return sum(self._raw_k_hist) / len(self._raw_k_hist)

    def _advance(self, bar: Bar, *, trade: bool):
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        hlc3 = (high + low + close) / 3.0
        prev_close = self._prev_bar_close
        if prev_close is None:
            tr = high - low
        else:
            tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        self._prev_bar_close = close
        src_data = hlc3
        tr_data = tr
        poles = int(self.config.poles)
        filter_main, filter1 = self._src_filter.pole(self._alpha, src_data, poles)
        tr_main, tr1 = self._tr_filter.pole(self._alpha, tr_data, poles)
        if self.config.fast_response:
            final_filter = (filter_main + filter1) / 2.0
            final_tr = (tr_main + tr1) / 2.0
        else:
            final_filter = filter_main
            final_tr = tr_main
        mult = float(self.config.tr_mult)
        hband = final_filter + final_tr * mult
        k = self._stoch_k(close)
        prev_filter = self._prev_final_filter
        prev_close_sig = self._prev_close
        prev_hband = self._prev_hband
        self._prev_final_filter = final_filter
        self._prev_close = close
        self._prev_hband = hband
        if k is None or prev_filter is None or prev_close_sig is None or prev_hband is None:
            return None
        gaussian_green = final_filter > prev_filter
        price_above = close > hband
        stoch_condition = k > float(self.config.stoch_high) or k < float(self.config.stoch_low)
        entry = gaussian_green and price_above and stoch_condition
        exit_sig = _crossed_under(prev_close_sig, prev_hband, close, hband)
        if not trade:
            return None
        return {"entry": entry, "exit": exit_sig}

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Completed-bar loss exit from the actual average entry price (restart safe)."""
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

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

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


    def _enter(self, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=qty,
            )
        )

    def on_stop(self) -> None:
        self._exit_pending = False
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._src_filter.reset()
        self._tr_filter.reset()
        self._rsi.reset()
        self._rsi_hist.clear()
        self._raw_k_hist.clear()
        self._prev_bar_close = None
        self._prev_final_filter = None
        self._prev_close = None
        self._prev_hband = None
