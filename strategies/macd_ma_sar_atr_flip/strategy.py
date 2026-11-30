from __future__ import annotations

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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "macd-ma-sar-atr-flip"


class _WilderRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value = 0.0
        self._pending: list[float] = []
        self._ready = False

    def update(self, src: float) -> float | None:
        if not self._ready:
            self._pending.append(src)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            self._ready = True
            return self.value
        self.value = ((self.length - 1) * self.value + src) / self.length
        return self.value

    def reset(self) -> None:
        self.value = 0.0
        self._pending.clear()
        self._ready = False


class _ParabolicSar:
    def __init__(self, start: float, increment: float, maximum: float) -> None:
        self._start = start
        self._increment = increment
        self._maximum = maximum
        self._highs: list[float] = []
        self._lows: list[float] = []
        self._closes: list[float] = []
        self.value: float | None = None
        self._extreme = 0.0
        self._acceleration = start
        self._below = True

    def update(self, high: float, low: float, close: float) -> float | None:
        if not self._closes:
            self._remember(high, low, close)
            return None
        if self.value is None:
            self._below = close > self._closes[-1]
            self._extreme = high if self._below else low
            self.value = self._lows[-1] if self._below else self._highs[-1]
            self._acceleration = self._start
        sar = self.value + self._acceleration * (self._extreme - self.value)
        if self._below:
            if sar > low:
                self._below = False
                sar = self._extreme
                self._extreme = low
                self._acceleration = self._start
            else:
                if high > self._extreme:
                    self._extreme = high
                    self._acceleration = min(self._acceleration + self._increment, self._maximum)
                sar = min(sar, *self._lows[-2:])
        else:
            if sar < high:
                self._below = True
                sar = self._extreme
                self._extreme = high
                self._acceleration = self._start
            else:
                if low < self._extreme:
                    self._extreme = low
                    self._acceleration = min(self._acceleration + self._increment, self._maximum)
                sar = max(sar, *self._highs[-2:])
        self.value = sar
        self._remember(high, low, close)
        return sar

    def _remember(self, high: float, low: float, close: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        if len(self._highs) > 2:
            self._highs.pop(0)
            self._lows.pop(0)
            self._closes.pop(0)

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self.value = None
        self._extreme = 0.0
        self._acceleration = self._start
        self._below = True


class MacdMaSarAtrFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    ma_length: PositiveInt = 50
    atr_length: PositiveInt = 14
    atr_tp_mult: PositiveFloat = 3.0
    sar_start: PositiveFloat = 0.04
    sar_increment: PositiveFloat = 0.02
    sar_max: PositiveFloat = 0.5
    timed_exit_bars: PositiveInt = 10
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MacdMaSarAtrFlip(Strategy):
    """MACD histogram zero-cross with EMA trend filter, SAR stop, and ATR take-profit.

    FMZ index 3759 (多周期MACD指标交易策略Multi-Timeframe-MACD-Trading-Strategy.md).
    Default Pine path: MA trend filter (EMA50), SAR trailing stop, ATR take-profit, timed
    losing exit after 10 bars. Divergence plots and optional ADX/percent TP branches omitted.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. When the source closes and opens on
    the same bar (opposite signal, or an exit plus a new entry signal), the position is
    closed reduce-only first and the entry is deferred until ``on_position_closed``
    proves the account flat with no pending orders. A plain SAR/ATR/timed exit latches
    (cancel open orders, keep closing reduce-only) until actually flat with nothing
    pending. After a restart the timed-exit reference is rebuilt from the actual average
    entry price; a net position without a strategy position record is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    exit latch and restart-safe exit reference.
    """

    def __init__(self, config: MacdMaSarAtrFlipConfig) -> None:
        super().__init__(config)
        if config.macd_fast >= config.macd_slow:
            raise ValueError("macd_fast must be less than macd_slow")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if min(float(config.sar_start), float(config.sar_increment), float(config.sar_max)) < 0.001:
            raise ValueError("sar_start, sar_increment and sar_max must be >= 0.001")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = ExponentialMovingAverage(int(config.macd_fast))
        self._slow = ExponentialMovingAverage(int(config.macd_slow))
        self._signal = ExponentialMovingAverage(int(config.macd_signal))
        self._ma = ExponentialMovingAverage(int(config.ma_length))
        self._atr_ema = ExponentialMovingAverage(int(config.atr_length))
        self._atr_rma = _WilderRma(int(config.atr_length))
        self._sar = _ParabolicSar(
            float(config.sar_start),
            float(config.sar_increment),
            float(config.sar_max),
        )
        self._prev_hist: float | None = None
        self._prev_close: float | None = None
        self._bars_since_entry = 0
        self._entry_price = 0.0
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
        if self._entry_price <= 0.0 and self._in_position():
            # Restart: rebuild the timed-exit reference from the actual average entry.
            self._entry_price = self._avg_entry()
        state = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if state is None:
            return

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        unrecorded = in_position and self._avg_entry() <= 0.0
        if self._exit_pending or unrecorded:
            # Net position without a strategy position record: exit rather than hold unprotected.
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return

        if in_position:
            self._bars_since_entry += 1
        else:
            self._bars_since_entry = 0

        exit_now = (
            (is_long and state["sell"])
            or (is_short and state["cover"])
            or (state["timed_exit"] and in_position)
        )
        after_long = is_long and not exit_now
        after_short = is_short and not exit_now
        entry: OrderSide | None = None
        if state["buy"] and not after_long:
            entry = OrderSide.BUY
        elif state["short"] and not after_short:
            entry = OrderSide.SELL

        if exit_now:
            self._bars_since_entry = 0
            if entry is not None:
                # Source closes and re-enters on this bar: close first, open when flat.
                self._stage(entry, close, opposite_open=True)
            else:
                self._latch_exit(True)
            return
        if entry is not None:
            self._stage(entry, close, opposite_open=in_position)

    def _in_position(self) -> bool:
        if self.portfolio is None:
            return False
        return self.portfolio.is_net_long(self.config.instrument_id) or self.portfolio.is_net_short(
            self.config.instrument_id,
        )

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the open position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._entry_price = 0.0
        self._bars_since_entry = 0
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        self._ma.update_raw(close)
        self._atr_ema.update_raw(close)
        if self._prev_close is not None:
            tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
            self._atr_rma.update(tr)
        self._prev_close = close
        sar = self._sar.update(high, low, close)

        if not (
            self._fast.initialized
            and self._slow.initialized
            and self._signal.initialized
            and self._ma.initialized
            and self._atr_ema.initialized
            and self._atr_rma._ready
            and sar is not None
        ):
            return None

        macd_line = float(self._fast.value) - float(self._slow.value)
        self._signal.update_raw(macd_line)
        if not self._signal.initialized:
            return None
        hist = macd_line - float(self._signal.value)
        prev_hist = self._prev_hist
        self._prev_hist = hist

        atr = float(self._atr_rma.value)
        long_tp = float(self._atr_ema.value) + atr * float(self.config.atr_tp_mult)
        short_tp = float(self._atr_ema.value) - atr * float(self.config.atr_tp_mult)
        ma = float(self._ma.value)

        buy = short_sig = sell = cover = timed = False
        if trade and prev_hist is not None:
            cross_up = prev_hist <= 0.0 < hist
            cross_dn = prev_hist >= 0.0 > hist
            buy = cross_up and close >= ma
            short_sig = cross_dn and close <= ma
            sell = close <= sar or high >= long_tp
            cover = close >= sar or low <= short_tp
            if self._bars_since_entry > int(self.config.timed_exit_bars) and self._entry_price > 0.0 and self.portfolio is not None:
                if self.portfolio.is_net_long(self.config.instrument_id) and close < self._entry_price:
                    timed = True
                if self.portfolio.is_net_short(self.config.instrument_id) and close > self._entry_price:
                    timed = True

        if not trade:
            return None
        return {
            "buy": buy,
            "short": short_sig,
            "sell": sell,
            "cover": cover,
            "timed_exit": timed,
        }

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
        self._bars_since_entry = 0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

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
        self._fast.reset()
        self._slow.reset()
        self._signal.reset()
        self._ma.reset()
        self._atr_ema.reset()
        self._atr_rma.reset()
        self._sar.reset()
        self._prev_hist = None
        self._prev_close = None
        self._bars_since_entry = 0
        self._entry_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
