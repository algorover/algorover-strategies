from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


class _TillsonT3:
    def __init__(self, length: int, volume_factor: float) -> None:
        self._emas = [ExponentialMovingAverage(length) for _ in range(6)]
        b = volume_factor
        b3 = b * b * b
        self._c1 = -b3
        self._c2 = 3.0 * b * b + 3.0 * b3
        self._c3 = -6.0 * b * b - 3.0 * b - 3.0 * b3
        self._c4 = 1.0 + 3.0 * b + b3 + 3.0 * b * b

    def update(self, price: float) -> float | None:
        stage = price
        for ema in self._emas:
            ema.update_raw(stage)
            if not ema.initialized:
                return None
            stage = ema.value
        values = [ema.value for ema in self._emas]
        return self._c1 * values[5] + self._c2 * values[4] + self._c3 * values[3] + self._c4 * values[2]

    def reset(self) -> None:
        for ema in self._emas:
            ema.reset()


class _WeightedMovingAverage:
    def __init__(self, period: int) -> None:
        self._period = period
        self._window: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self._window.append(value)
        if len(self._window) < self._period:
            return None
        denom = self._period * (self._period + 1) / 2.0
        return sum(v * (i + 1) for i, v in enumerate(self._window)) / denom

    def reset(self) -> None:
        self._window.clear()


class _MavilimW:
    def __init__(self, fmal: int, smal: int) -> None:
        tmal = fmal + smal
        fmal2 = smal + tmal
        ftmal = tmal + fmal2
        smal2 = fmal2 + ftmal
        self._stages = [
            _WeightedMovingAverage(fmal),
            _WeightedMovingAverage(smal),
            _WeightedMovingAverage(tmal),
            _WeightedMovingAverage(fmal2),
            _WeightedMovingAverage(ftmal),
            _WeightedMovingAverage(smal2),
        ]

    def update(self, close: float) -> float | None:
        stage = close
        for wma in self._stages:
            nxt = wma.update(stage)
            if nxt is None:
                return None
            stage = nxt
        return stage

    def reset(self) -> None:
        for wma in self._stages:
            wma.reset()


STRATEGY_SLUG = "t3-mavilim-combo-flip"


class T3MavilimComboFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    use_t3: bool = True
    use_t3_fibo: bool = True
    use_mavilim: bool = True
    stop_loss_pct: PositiveFloat = 3.0
    t3_length: PositiveInt = 8
    t3_volume_factor: PositiveFloat = 0.7
    t3_fibo_length: PositiveInt = 5
    t3_fibo_volume_factor: PositiveFloat = 0.618
    fmal: PositiveInt = 3
    smal: PositiveInt = 5
    bars_since_close_under: PositiveInt = 5
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class T3MavilimComboFlip(Strategy):
    """T3, T3-Fibo and MavilimW combined long/short flip with percent stop.

    FMZ index 3265 (Combined-Moving-Average-Crossover-Strategy.md).
    Default Pine toggles enable all three legs; combined entry is sticky
    ``close > T3 & close > MAVW & T32 > T3`` (short symmetric). ``barssince``
    gating selects fresh long/short vs close events. ``strategy.exit`` applies
    a 3% stop from average entry. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. Managed ``order_fraction`` sizing replaces Pine equity sizing.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite entry closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. ``stop_loss_pct`` is checked on every completed bar from the
    actual average entry price (the port armed its stop before the entry filled, so the
    stop never became active) and latches (cancel open orders, keep closing) until flat
    with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stateless stop_loss_pct from avg_px_open and exit latch.
    """

    def __init__(self, config: T3MavilimComboFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._t3 = _TillsonT3(int(config.t3_length), float(config.t3_volume_factor))
        self._t3_fibo = _TillsonT3(int(config.t3_fibo_length), float(config.t3_fibo_volume_factor))
        self._mav = _MavilimW(int(config.fmal), int(config.smal))
        self._closes: deque[float] = deque(maxlen=64)
        self._t3_hist: deque[float] = deque(maxlen=64)
        self._t32_hist: deque[float] = deque(maxlen=64)
        self._mav_hist: deque[float] = deque(maxlen=64)
        self._bars_since_long = 10**9
        self._bars_since_long_close = 10**9
        self._bars_since_short = 10**9
        self._bars_since_short_close = 10**9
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        long_plot, long_close_plot, short_plot, short_close_plot = signals

        closing = False
        if long_close_plot and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
            closing = True
            is_long = False
        if short_close_plot and is_short:
            self.close_all_positions(trade_id, reduce_only=True)
            closing = True
            is_short = False

        if long_plot and not is_long:
            side = OrderSide.BUY
        elif short_plot and not is_short:
            side = OrderSide.SELL
        else:
            return
        close = bar.close.as_double()
        if in_position:
            # Close the old position first; open only once actually flat.
            self._deferred_entry = (side, close)
            if not closing:
                self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        hl2c = (high + low + 2.0 * close) / 4.0
        t3 = self._t3.update(hl2c)
        t32 = self._t3_fibo.update(hl2c)
        mavw = self._mav.update(close)
        if t3 is None or t32 is None or mavw is None:
            return None

        self._closes.append(close)
        self._t3_hist.append(t3)
        self._t32_hist.append(t32)
        self._mav_hist.append(mavw)

        if not trade:
            return (False, False, False, False)

        cfg = self.config
        bsc = int(cfg.bars_since_close_under)
        closes = list(self._closes)
        t3s = list(self._t3_hist)
        t32s = list(self._t32_hist)
        mavs = list(self._mav_hist)

        def crossed_over(a_prev: float, b_prev: float, a: float, b: float) -> bool:
            return a_prev <= b_prev and a > b

        def crossed_under(a_prev: float, b_prev: float, a: float, b: float) -> bool:
            return a_prev >= b_prev and a < b

        def bars_since_cross_under_price_vs_line(line_hist: list[float]) -> int:
            for i in range(1, len(closes)):
                idx = -i
                prev_idx = idx - 1
                if closes[prev_idx] >= line_hist[prev_idx] and closes[idx] < line_hist[idx]:
                    return i - 1
            return bsc + 1

        def bars_since_cross_over_price_vs_line(line_hist: list[float]) -> int:
            for i in range(1, len(closes)):
                idx = -i
                prev_idx = idx - 1
                if closes[prev_idx] <= line_hist[prev_idx] and closes[idx] > line_hist[idx]:
                    return i - 1
            return bsc + 1

        prev_close = closes[-2] if len(closes) >= 2 else close
        prev_t3 = t3s[-2] if len(t3s) >= 2 else t3
        prev_t32 = t32s[-2] if len(t32s) >= 2 else t32
        prev_mav = mavs[-2] if len(mavs) >= 2 else mavw

        longchosen = longclosechosen = shortchosen = shortclosechosen = False

        if cfg.use_t3 and not cfg.use_t3_fibo and not cfg.use_mavilim:
            longchosen = crossed_over(prev_close, prev_t3, close, t3) and (
                bars_since_cross_under_price_vs_line(t3s) > bsc
            )
            longclosechosen = crossed_under(prev_close, prev_t3, close, t3)
            shortchosen = crossed_under(prev_close, prev_t3, close, t3) and (
                bars_since_cross_over_price_vs_line(t3s) > bsc
            )
            shortclosechosen = crossed_over(prev_close, prev_t3, close, t3)
        elif not cfg.use_t3 and cfg.use_t3_fibo and not cfg.use_mavilim:
            longchosen = crossed_over(prev_t32, prev_t3, t32, t3)
            longclosechosen = crossed_under(prev_t32, prev_t3, t32, t3)
            shortchosen = crossed_under(prev_t32, prev_t3, t32, t3)
            shortclosechosen = crossed_over(prev_t32, prev_t3, t32, t3)
        elif not cfg.use_t3 and not cfg.use_t3_fibo and cfg.use_mavilim:
            longchosen = crossed_over(prev_close, prev_mav, close, mavw) and (
                bars_since_cross_under_price_vs_line(mavs) > bsc
            )
            longclosechosen = crossed_under(prev_close, prev_mav, close, mavw)
            shortchosen = crossed_under(prev_close, prev_mav, close, mavw) and (
                bars_since_cross_over_price_vs_line(mavs) > bsc
            )
            shortclosechosen = crossed_over(prev_close, prev_mav, close, mavw)
        elif cfg.use_t3 and cfg.use_t3_fibo and cfg.use_mavilim:
            longchosen = close > t3 and close > mavw and t32 > t3
            longclosechosen = close < t3 and close < mavw and t32 < t3
            shortchosen = close < t3 and close < mavw and t32 < t3
            shortclosechosen = close > t3 and close > mavw and t32 > t3
        elif cfg.use_t3 and cfg.use_t3_fibo and not cfg.use_mavilim:
            longchosen = (
                crossed_over(prev_t32, prev_t3, t32, t3) and close > t3
            ) or (
                t32 > t3
                and crossed_over(prev_close, prev_t3, close, t3)
                and bars_since_cross_under_price_vs_line(t3s) > bsc
            )
            longclosechosen = (
                crossed_under(prev_t32, prev_t3, t32, t3) and close < t3
            ) or (t32 < t3 and crossed_under(prev_close, prev_t3, close, t3))
            shortchosen = (
                crossed_under(prev_t32, prev_t3, t32, t3) and close < t3
            ) or (
                t32 < t3
                and crossed_under(prev_close, prev_t3, close, t3)
                and bars_since_cross_over_price_vs_line(t3s) > bsc
            )
            shortclosechosen = (
                crossed_over(prev_t32, prev_t3, t32, t3) and close > t3
            ) or (t32 > t3 and crossed_over(prev_close, prev_t3, close, t3))
        elif not cfg.use_t3 and cfg.use_t3_fibo and cfg.use_mavilim:
            longchosen = (
                crossed_over(prev_t32, prev_t3, t32, t3) and close > mavw
            ) or (
                t32 > t3
                and crossed_over(prev_close, prev_mav, close, mavw)
                and bars_since_cross_under_price_vs_line(mavs) > bsc
            )
            longclosechosen = (
                crossed_under(prev_t32, prev_t3, t32, t3) and close < mavw
            ) or (t32 < t3 and crossed_under(prev_close, prev_mav, close, mavw))
            shortchosen = (
                crossed_under(prev_t32, prev_t3, t32, t3) and close < mavw
            ) or (
                t32 < t3
                and crossed_under(prev_close, prev_mav, close, mavw)
                and bars_since_cross_over_price_vs_line(mavs) > bsc
            )
            shortclosechosen = (
                crossed_over(prev_t32, prev_t3, t32, t3) and close > mavw
            ) or (t32 > t3 and crossed_over(prev_close, prev_mav, close, mavw))
        elif cfg.use_t3 and not cfg.use_t3_fibo and cfg.use_mavilim:
            longchosen = (
                crossed_over(prev_close, prev_t3, close, t3)
                and bars_since_cross_under_price_vs_line(t3s) > bsc
                and close > mavw
            ) or (
                crossed_over(prev_close, prev_mav, close, mavw)
                and bars_since_cross_under_price_vs_line(mavs) > bsc
                and close > t3
            )
            longclosechosen = (
                crossed_under(prev_close, prev_t3, close, t3) and close < mavw
            ) or (crossed_under(prev_close, prev_mav, close, mavw) and close < t3)
            shortchosen = (
                crossed_under(prev_close, prev_t3, close, t3)
                and bars_since_cross_over_price_vs_line(t3s) > bsc
                and close < mavw
            ) or (
                crossed_under(prev_close, prev_mav, close, mavw)
                and bars_since_cross_over_price_vs_line(mavs) > bsc
                and close < t3
            )
            shortclosechosen = (
                crossed_over(prev_close, prev_t3, close, t3) and close > mavw
            ) or (crossed_over(prev_close, prev_mav, close, mavw) and close > t3)

        long_plot = longchosen and self._bars_since_long > self._bars_since_long_close
        long_close_plot = longclosechosen and self._bars_since_long_close > self._bars_since_long
        short_plot = shortchosen and self._bars_since_short > self._bars_since_short_close
        short_close_plot = shortclosechosen and self._bars_since_short_close > self._bars_since_short

        if longchosen:
            self._bars_since_long = 0
        else:
            self._bars_since_long += 1
        if longclosechosen:
            self._bars_since_long_close = 0
        else:
            self._bars_since_long_close += 1
        if shortchosen:
            self._bars_since_short = 0
        else:
            self._bars_since_short += 1
        if shortclosechosen:
            self._bars_since_short_close = 0
        else:
            self._bars_since_short_close += 1

        return long_plot, long_close_plot, short_plot, short_close_plot

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill, compared scaled by 100."""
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

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._t3.reset()
        self._t3_fibo.reset()
        self._mav.reset()
        self._closes.clear()
        self._t3_hist.clear()
        self._t32_hist.clear()
        self._mav_hist.clear()
        self._bars_since_long = 10**9
        self._bars_since_long_close = 10**9
        self._bars_since_short = 10**9
        self._bars_since_short_close = 10**9
