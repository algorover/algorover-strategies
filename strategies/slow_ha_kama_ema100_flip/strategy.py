from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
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

STRATEGY_SLUG = "slow-ha-kama-ema100-flip"


class _Kama:
    """Kaufman AMA matching Pine ``kama(close, amaLength)`` in the source."""

    def __init__(self, length: int, fast_end: float, slow_end: float) -> None:
        self._length = length
        self._fast_end = fast_end
        self._slow_end = slow_end
        self._diff: deque[float] = deque(maxlen=length)
        self._closes: deque[float] = deque(maxlen=length + 1)
        self.value: float | None = None

    def update(self, price: float) -> float | None:
        if self._closes:
            self._diff.append(abs(price - self._closes[-1]))
        self._closes.append(price)
        if len(self._closes) <= self._length or len(self._diff) < self._length:
            if self.value is None:
                self.value = price
            return None
        signal = abs(price - self._closes[0])
        noise = sum(self._diff)
        efratio = (signal / noise) if noise != 0.0 else 1.0
        smooth = (efratio * (self._fast_end - self._slow_end) + self._slow_end) ** 2
        prev = self.value if self.value is not None else price
        self.value = prev + smooth * (price - prev)
        return self.value

    def reset(self) -> None:
        self._diff.clear()
        self._closes.clear()
        self.value = None


class SlowHaKamaEma100FlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ha_period: PositiveInt = 6
    fast_end: PositiveFloat = 0.666
    slow_end: PositiveFloat = 0.0645
    kama_length: PositiveInt = 1
    ema_length: PositiveInt = 100
    use_ema: bool = True
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class SlowHaKamaEma100Flip(Strategy):
    """Slow Heiken Ashi (from regular OHLC) body-shrink vs EMA100 flip.

    FMZ index 4598 (慢速Heiken-Ashi指数均线交易策略Slow-Heiken-Ashi-Exponential-Moving-Average-Trading-Strategy.md).
    Heiken Ashi is synthesized from regular OHLC: SMA(open/high/low/close, 6) then
    ``vClose=(Om+Hm+Lm+Cm)/4`` and ``vOpen=kama(vClose[1], 1)``. Catalog bars are
    regular 15-minute OHLC, not HA bar type. Long when ``close > ema(100)`` and HA
    body shrinks; short when ``close < ema(100)`` and body shrinks. Pine
    ``(vOpen<vClose or vOpen>vClose)`` is true whenever the body is non-zero.
    ``strategy.close`` sits inside ``if long`` / ``if short`` and uses
    ``close_long[2] or close_short[2]`` where those flags are
    ``longcondition and crossunder(open, vClose)`` and the short counterpart.
    Source ``period: 15m`` → ``15-MINUTE-LAST-EXTERNAL``.
    ``order_fraction`` replaces unspecified Pine qty.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat with
    no pending orders. The added ``stop_loss_pct`` loss exit (not in the source) closes
    reduce-only when a completed bar's high/low breaches the percentage from the actual
    average entry price (rebuilt from the cache after a restart), then latches (cancel open
    orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: SlowHaKamaEma100FlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        p = int(config.ha_period)
        self._sma_o = SimpleMovingAverage(p)
        self._sma_h = SimpleMovingAverage(p)
        self._sma_l = SimpleMovingAverage(p)
        self._sma_c = SimpleMovingAverage(p)
        self._kama = _Kama(int(config.kama_length), float(config.fast_end), float(config.slow_end))
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._sma100 = SimpleMovingAverage(int(config.ema_length))
        self._prev_v_close: float | None = None
        self._prev_size: float | None = None
        self._prev_open: float | None = None
        self._prev_v_close_cross: float | None = None
        self._close_long_hist: deque[bool] = deque(maxlen=3)
        self._close_short_hist: deque[bool] = deque(maxlen=3)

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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if state is None:
            return
        long_sig, short_sig, delayed_close = state
        # A freshly submitted entry has no position yet, so the source's same-bar
        # delayed close only ever applies to a position that was already open.
        if long_sig:
            if not self._has_pending() and not is_long:
                self._flip_or_enter(OrderSide.BUY, close, opposite_open=is_short)
                is_short = False
            if delayed_close and is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                is_long = False
        if short_sig:
            if not self._has_pending() and not is_short:
                self._flip_or_enter(OrderSide.SELL, close, opposite_open=is_long)
                is_long = False
            if delayed_close and is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _flip_or_enter(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)


    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool] | None:
        o = bar.open.as_double()
        h = bar.high.as_double()
        low = bar.low.as_double()
        c = bar.close.as_double()
        self._sma_o.update_raw(o)
        self._sma_h.update_raw(h)
        self._sma_l.update_raw(low)
        self._sma_c.update_raw(c)
        if self.config.use_ema:
            self._ema.update_raw(c)
            ma_ready = self._ema.initialized
            ma100 = float(self._ema.value) if ma_ready else None
        else:
            self._sma100.update_raw(c)
            ma_ready = self._sma100.initialized
            ma100 = float(self._sma100.value) if ma_ready else None
        if not (
            self._sma_o.initialized
            and self._sma_h.initialized
            and self._sma_l.initialized
            and self._sma_c.initialized
        ):
            self._prev_open = o
            return None
        v_close = (
            float(self._sma_o.value)
            + float(self._sma_h.value)
            + float(self._sma_l.value)
            + float(self._sma_c.value)
        ) / 4.0
        if self._prev_v_close is None:
            self._prev_v_close = v_close
            self._prev_open = o
            self._prev_v_close_cross = v_close
            return None
        v_open = self._kama.update(self._prev_v_close)
        self._prev_v_close = v_close
        if v_open is None or not ma_ready or ma100 is None:
            self._prev_open = o
            self._prev_v_close_cross = v_close
            return None
        size = abs(v_open - v_close)
        prev_size = self._prev_size
        self._prev_size = size
        prev_open = self._prev_open
        prev_vc = self._prev_v_close_cross
        self._prev_open = o
        self._prev_v_close_cross = v_close
        if prev_size is None or prev_open is None or prev_vc is None:
            return None
        long_cond = c > ma100
        short_cond = c < ma100
        shrinking = size < prev_size
        nonzero_body = v_open != v_close
        long_sig = long_cond and shrinking and nonzero_body
        short_sig = short_cond and shrinking and nonzero_body
        close_long = long_cond and prev_open > prev_vc and o < v_close
        close_short = short_cond and prev_open < prev_vc and o > v_close
        self._close_long_hist.append(close_long)
        self._close_short_hist.append(close_short)
        delayed_close = False
        if len(self._close_long_hist) >= 3:
            delayed_close = self._close_long_hist[0] or self._close_short_hist[0]
        if not trade:
            return False, False, False
        return long_sig, short_sig, delayed_close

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
        self._sma_o.reset()
        self._sma_h.reset()
        self._sma_l.reset()
        self._sma_c.reset()
        self._kama.reset()
        self._ema.reset()
        self._sma100.reset()
        self._prev_v_close = None
        self._prev_size = None
        self._prev_open = None
        self._prev_v_close_cross = None
        self._close_long_hist.clear()
        self._close_short_hist.clear()
        self._exit_pending = False
        self._deferred_entry = None
