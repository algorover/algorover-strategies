from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "kana-candle-sr-breakout"


def rma_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 1.0 / period
    return alpha * value + (1.0 - alpha) * prev


class KanaCandleSrBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sr_bar_type: BarType
    sma_length: PositiveInt = 20
    ema_trend_length: PositiveInt = 200
    atr_length: PositiveInt = 200
    atr_mult_1: PositiveFloat = 1.0
    atr_mult_2: PositiveFloat = 2.0
    atr_mult_3: PositiveFloat = 3.0
    macd_fast: PositiveInt = 120
    macd_slow: PositiveInt = 260
    macd_signal: PositiveInt = 90
    use_sr_filter: bool = True
    sr_lookback: PositiveInt = 240
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class KanaCandleSrBreakout(Strategy):
    """SMA/EMA trend Kana candle breakout with ATR channel exits.

    FMZ index 3227 (Kana-Candle-Breakout-Strategy-Based-on-Moving-Average-and-Support-Resistance.md).
    Long when SMA above EMA200, prior HA candle bullish, rising SMA, close below upper1
    ATR band, MACD histogram positive, and optional 4h S/R position > 100. Exits when
    close exceeds upper3 or drops below lower2 (symmetric for shorts). Heikin Ashi
    approximated on signal bars. ``srTimeFrame`` 240m → separate ``sr_bar_type`` 4-HOUR
    feed; ``rsPos`` uses ``support[srTimeFrame]`` / ``resistance[srTimeFrame]`` on the
    signal timeframe (240-bar lag). Source backtest ``period: 1h``.
    Managed ``order_fraction`` replaces fixed qty.

    Review 2026-08-13: ``rsPos`` lagged S/R was missing — used current 4h high/low
    instead of the 240 signal-bar offset from Pine.

    The ATR channel exits are re-anchored to the moving SMA every bar, so they are
    signal exits rather than a loss bound.

    Managed runtime: opening orders go only through the shared capital-fraction
    decision with the Runtime exposure snapshot. An opposite entry, or a channel exit followed by an entry, closes the open
    position reduce-only first and defers the new entry until ``on_position_closed``
    proves the account flat with no pending orders. The added ``stop_loss_pct`` loss
    exit (not in the source) closes reduce-only when a completed bar breaches the
    percentage from the actual average entry price, then latches (cancel open orders,
    keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: KanaCandleSrBreakoutConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.sr_bar_type = config.sr_bar_type
        self._sma = SimpleMovingAverage(int(config.sma_length))
        self._trend = ExponentialMovingAverage(int(config.ema_trend_length))
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow))
        self._macd_sig = ExponentialMovingAverage(int(config.macd_signal))
        self._prev_mid: float | None = None
        self._prev_close: float | None = None
        self._atr_rma: float | None = None
        self._warmup_bars = 0
        self._prev_ha_open: float | None = None
        self._prev_ha_close: float | None = None
        self._sr_high: float | None = None
        self._sr_low: float | None = None
        self._sr_history: deque[tuple[float, float]] = deque(
            maxlen=int(config.sr_lookback) + 1
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.sr_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.sr_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            if data.bar_type == self.signal_bar_type:
                self._advance_signal(data, trade=False)
            elif data.bar_type == self.sr_bar_type:
                self._advance_sr(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.sr_bar_type:
            self._advance_sr(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return
        signals = self._advance_signal(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )):
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        long_cond, short_cond, long_exit, short_exit, close = signals
        exiting = (is_long and long_exit) or (is_short and short_exit)
        if exiting:
            is_long = is_short = False
        side = None
        if long_cond and not is_long:
            side = OrderSide.BUY
        elif short_cond and not is_short:
            side = OrderSide.SELL
        if in_position and (exiting or side is not None):
            # Close first; any new entry opens only once actually flat.
            if side is not None:
                self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if side is not None:
            self._enter(side, close)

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
        """Percent stop from the actual average fill; a missing record fails closed."""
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

    def _ha(self, open_: float, high: float, low: float, close: float) -> tuple[float, float]:
        ha_close = (open_ + high + low + close) / 4.0
        if self._prev_ha_open is None or self._prev_ha_close is None:
            ha_open = (open_ + close) / 2.0
        else:
            ha_open = (self._prev_ha_open + self._prev_ha_close) / 2.0
        return ha_open, ha_close

    def _advance_sr(self, bar: Bar) -> None:
        self._sr_high = bar.high.as_double()
        self._sr_low = bar.low.as_double()

    def _advance_signal(
        self, bar: Bar, *, trade: bool,
    ) -> tuple[bool, bool, bool, bool, float] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        open_ = bar.open.as_double()
        close = bar.close.as_double()

        ha_open, ha_close = self._ha(open_, high, low, close)
        prev_ha_open = self._prev_ha_open
        prev_ha_close = self._prev_ha_close

        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._atr_rma = rma_next(self._atr_rma, tr, int(self.config.atr_length))
        self._warmup_bars += 1
        atr = self._atr_rma if self._atr_rma is not None else 0.0

        self._sma.update_raw(close)
        self._trend.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        if self._macd_fast.initialized and self._macd_slow.initialized:
            macd = float(self._macd_fast.value) - float(self._macd_slow.value)
            self._macd_sig.update_raw(macd)
        hist = 0.0
        if self._macd_sig.initialized and self._macd_fast.initialized and self._macd_slow.initialized:
            macd = float(self._macd_fast.value) - float(self._macd_slow.value)
            hist = macd - float(self._macd_sig.value)

        prev_mid = self._prev_mid
        mid = float(self._sma.value) if self._sma.initialized else None
        trend = float(self._trend.value) if self._trend.initialized else None

        self._prev_ha_open = ha_open
        self._prev_ha_close = ha_close
        if mid is None or trend is None or prev_mid is None or prev_ha_open is None or prev_ha_close is None:
            self._prev_mid = mid
            self._prev_close = close
            return None
        if self._warmup_bars < int(self.config.atr_length):
            self._prev_mid = mid
            return None

        m1 = float(self.config.atr_mult_1)
        m2 = float(self.config.atr_mult_2)
        m3 = float(self.config.atr_mult_3)
        upper1 = mid + atr * m1
        upper2 = mid + atr * m2
        upper3 = mid + atr * m3
        lower1 = mid - atr * m1
        lower2 = mid - atr * m2
        lower3 = mid - atr * m3

        rs_ok_long = rs_ok_short = True
        lag = int(self.config.sr_lookback)
        if self.config.use_sr_filter and len(self._sr_history) >= lag:
            lag_high, lag_low = self._sr_history[-lag]
            span = lag_high - lag_low
            if span > 0.0:
                rs_pos = (close - lag_low) / span * 100.0
                rs_ok_long = rs_pos > 100.0
                rs_ok_short = rs_pos < 0.0

        long_cond = (
            mid > trend
            and prev_ha_open < prev_ha_close
            and mid > prev_mid
            and close < upper1
            and hist > 0.0
            and rs_ok_long
        )
        short_cond = (
            mid < trend
            and prev_ha_open > prev_ha_close
            and mid < prev_mid
            and close > lower1
            and hist < 0.0
            and rs_ok_short
        )
        long_exit = close > upper3 or close < lower2
        short_exit = close < lower3 or close > upper2

        self._prev_mid = mid
        self._prev_close = close
        if self._sr_high is not None and self._sr_low is not None:
            self._sr_history.append((self._sr_high, self._sr_low))
        if not trade:
            return None
        return long_cond, short_cond, long_exit, short_exit, close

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
        self.unsubscribe_bars(self.sr_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._sma.reset()
        self._trend.reset()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_sig.reset()
        self._prev_mid = None
        self._prev_close = None
        self._atr_rma = None
        self._warmup_bars = 0
        self._prev_ha_open = None
        self._prev_ha_close = None
        self._sr_high = None
        self._sr_low = None
        self._sr_history.clear()
