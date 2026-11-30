from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "multi-supertrend-atr-god"


def _hl2(high: float, low: float) -> float:
    return (high + low) / 2.0


def _hlcc4(high: float, low: float, close: float) -> float:
    return (high + low + close + close) / 4.0


class _SuperTrendEngine:
    def __init__(self, multiplier: float, *, entry_enabled: bool, long_trend: str, short_trend: str) -> None:
        self.multiplier = multiplier
        self.entry_enabled = entry_enabled
        self.long_trend = long_trend
        self.short_trend = short_trend
        self.up: float | None = None
        self.down: float | None = None
        self.trend = 1
        self.prev_trend = 1
        self.prev_close: float | None = None

    def update(self, src: float, close: float, atr: float) -> tuple[bool, bool]:
        raw_up = src - self.multiplier * atr
        raw_down = src + self.multiplier * atr
        if self.up is None or self.down is None:
            prior_up, prior_down = raw_up, raw_down
            self.up, self.down = raw_up, raw_down
        else:
            prior_up, prior_down = self.up, self.down
            prev_close = close if self.prev_close is None else self.prev_close
            self.up = max(raw_up, prior_up) if prev_close > prior_up else raw_up
            self.down = min(raw_down, prior_down) if prev_close < prior_down else raw_down
        self.prev_trend = self.trend
        if self.trend == -1 and close > prior_down:
            self.trend = 1
        elif self.trend == 1 and close < prior_up:
            self.trend = -1
        self.prev_close = close
        buy = self.trend == 1 and self.prev_trend == -1
        sell = self.trend == -1 and self.prev_trend == 1
        return buy, sell

    def reset(self) -> None:
        self.up = self.down = self.prev_close = None
        self.trend = self.prev_trend = 1


class MultiSupertrendAtrGodConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    nnatr_length: PositiveInt = 100
    nnatr_loss: PositiveFloat = 4.5
    rr_ratio: PositiveFloat = 1.5
    vol_ma_length: PositiveInt = 200
    atrlim_length: PositiveInt = 50
    atrlim_ma_length: PositiveInt = 400
    atrlim_high: PositiveFloat = 1000.0
    atrlim_low: PositiveFloat = 0.0003
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MultiSupertrendAtrGod(Strategy):
    """Multi-SuperTrend entries with ATR limiter, volume filter, and ATR bracket exit.

    FMZ index 3382 (Moving-Average-Price-Based-Trading-Strategy.md). Executable Pine
    is TradeSmart ``ATR GOD Strategy``: SuperTrend 1/3/4 entry flips (ST2 disabled),
    default volume + ATR-under-MA limiters, ATR bracket exit (``nnatr_loss`` /
    ``rr_ratio``). Waddah/session/date/PineConnector branches omitted (defaults off
    or ``Not specified``). Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Managed runtime (Strategy Refactor V3): every opening is sized by
    ``capital_fraction_decision`` with the Runtime exposure snapshot. A flip closes
    the opposite position reduce-only first and opens the new side only from
    ``on_position_closed`` once flat with no pending orders. The ATR bracket levels
    are re-anchored to every bar close, so an added ``stop_loss_pct`` stop from the
    actual average fill cancels open orders and latches reduce-only closing until
    flat (no entry on that path).
    """

    def __init__(self, config: MultiSupertrendAtrGodConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction exposure envelope must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.nnatr_loss < 0.1:
            raise ValueError("nnatr_loss must be at least 0.1")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._atr1 = AverageTrueRange(20, ma_type=MovingAverageType.WILDER)
        self._atr2 = AverageTrueRange(5, ma_type=MovingAverageType.WILDER)
        self._atr3 = AverageTrueRange(10, ma_type=MovingAverageType.WILDER)
        self._atr4 = AverageTrueRange(20, ma_type=MovingAverageType.WILDER)
        self._nnatr_atr = AverageTrueRange(int(config.nnatr_length), ma_type=MovingAverageType.WILDER)
        self._atrlim_atr = AverageTrueRange(int(config.atrlim_length), ma_type=MovingAverageType.WILDER)
        self._st1 = _SuperTrendEngine(2.0, entry_enabled=True, long_trend="uptrend", short_trend="downtrend")
        self._st2 = _SuperTrendEngine(15.0, entry_enabled=False, long_trend="uptrend", short_trend="downtrend")
        self._st3 = _SuperTrendEngine(3.0, entry_enabled=True, long_trend="uptrend", short_trend="downtrend")
        self._st4 = _SuperTrendEngine(10.0, entry_enabled=True, long_trend="uptrend", short_trend="downtrend")
        vol_len = int(config.vol_ma_length)
        lim_len = int(config.atrlim_length)
        ma_len = int(config.atrlim_ma_length)
        self._volumes: deque[float] = deque(maxlen=vol_len)
        self._atrlim_vals: deque[float] = deque(maxlen=ma_len)
        self._prev_buy = [False, False, False, False]
        self._prev_sell = [False, False, False, False]
        self._long_stop = 0.0
        self._long_tp = 0.0
        self._short_stop = 0.0
        self._short_tp = 0.0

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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._update(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and self._stop_hit(high, low, is_long=is_long)):
            self._latch_exit(in_position)
            return
        if signals is None or self._has_pending():
            return
        if is_long:
            if low <= self._long_stop or high >= self._long_tp:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
        elif is_short:
            if high >= self._short_stop or low <= self._short_tp:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
        if signals["long"] and not is_long:
            self._open_or_flip(OrderSide.BUY, close, signals["nnatr"], is_short)
        elif signals["short"] and not is_short:
            self._open_or_flip(OrderSide.SELL, close, signals["nnatr"], is_long)

    def _open_or_flip(self, side: OrderSide, price: float, nnatr: float, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price, nnatr)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price, nnatr)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, nnatr = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price, nnatr)

    def _latch_exit(self, in_position: bool) -> None:
        """Cancel open orders and keep closing until actually flat with nothing pending."""
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average fill; a missing record fails closed."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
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

    def _update(self, bar: Bar) -> dict | None:
        h = bar.high.as_double()
        l = bar.low.as_double()
        c = bar.close.as_double()
        vol = bar.volume.as_double()
        src1 = _hl2(h, l)
        src2 = _hlcc4(h, l, c)
        src3 = _hl2(h, l)
        src4 = _hl2(h, l)
        for atr in (self._atr1, self._atr2, self._atr3, self._atr4, self._nnatr_atr, self._atrlim_atr):
            atr.update_raw(h, l, c)
        self._volumes.append(vol)
        if not all(
            x.initialized
            for x in (
                self._atr1,
                self._atr2,
                self._atr3,
                self._atr4,
                self._nnatr_atr,
                self._atrlim_atr,
            )
        ):
            return None
        if len(self._volumes) < int(self.config.vol_ma_length):
            return None
        atrlim_val = round(self._atrlim_atr.value, 5)
        self._atrlim_vals.append(atrlim_val)
        if len(self._atrlim_vals) < int(self.config.atrlim_ma_length):
            return None
        atrlim_ma = sum(self._atrlim_vals) / len(self._atrlim_vals)
        vol_ma = sum(self._volumes) / len(self._volumes)
        filters_ok = (
            vol > vol_ma
            and atrlim_val < atrlim_ma
            and atrlim_val < float(self.config.atrlim_high)
            and atrlim_val > float(self.config.atrlim_low)
        )
        buys = [
            self._st1.update(src1, c, self._atr1.value),
            self._st2.update(src2, c, self._atr2.value),
            self._st3.update(src3, c, self._atr3.value),
            self._st4.update(src4, c, self._atr4.value),
        ]
        engines = [self._st1, self._st2, self._st3, self._st4]
        long_trigger = short_trigger = False
        for idx, (buy, sell) in enumerate(buys):
            if not engines[idx].entry_enabled:
                continue
            if buy and not self._prev_buy[idx]:
                long_trigger = True
            if sell and not self._prev_sell[idx]:
                short_trigger = True
            self._prev_buy[idx] = buy
            self._prev_sell[idx] = sell
        long_ok = short_ok = True
        for eng in engines:
            if eng.trend == 1:
                if eng.long_trend == "downtrend":
                    long_ok = False
                if eng.short_trend == "downtrend":
                    short_ok = False
            else:
                if eng.long_trend == "uptrend":
                    long_ok = False
                if eng.short_trend == "uptrend":
                    short_ok = False
        nnatr = round(self._nnatr_atr.value, 5)
        profit_mult = float(self.config.nnatr_loss) * float(self.config.rr_ratio)
        self._long_tp = c + nnatr * profit_mult
        self._long_stop = c - nnatr * float(self.config.nnatr_loss)
        self._short_tp = c - nnatr * profit_mult
        self._short_stop = c + nnatr * float(self.config.nnatr_loss)
        return {
            "long": long_trigger and long_ok and filters_ok,
            "short": short_trigger and short_ok and filters_ok,
            "nnatr": nnatr,
        }

    def _enter(self, side: OrderSide, price: float, nnatr: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )
        profit_mult = float(self.config.nnatr_loss) * float(self.config.rr_ratio)
        if side == OrderSide.BUY:
            self._long_tp = price + nnatr * profit_mult
            self._long_stop = price - nnatr * float(self.config.nnatr_loss)
        else:
            self._short_tp = price - nnatr * profit_mult
            self._short_stop = price + nnatr * float(self.config.nnatr_loss)

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat equity or zero reservations."""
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        for atr in (self._atr1, self._atr2, self._atr3, self._atr4, self._nnatr_atr, self._atrlim_atr):
            atr.reset()
        for st in (self._st1, self._st2, self._st3, self._st4):
            st.reset()
        self._volumes.clear()
        self._atrlim_vals.clear()
        self._prev_buy = [False, False, False, False]
        self._prev_sell = [False, False, False, False]
        self._exit_pending = False
        self._deferred_entry = None
