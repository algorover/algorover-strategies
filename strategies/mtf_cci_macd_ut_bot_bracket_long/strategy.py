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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "mtf-cci-macd-ut-bot-bracket-long"


class _SmaTr:
    """Simple moving average of true range (Pine ``ta.sma(ta.tr, AP)``)."""

    def __init__(self, period: int) -> None:
        self._values: deque[float] = deque(maxlen=period)
        self._prev_close: float | None = None
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        self._values.append(tr)
        if len(self._values) < self._values.maxlen:
            return None
        self.value = sum(self._values) / len(self._values)
        return self.value


class _Cci:
    def __init__(self, period: int) -> None:
        self._period = period
        self._typicals: deque[float] = deque(maxlen=period)

    @property
    def initialized(self) -> bool:
        return len(self._typicals) == self._period

    def update(self, typical: float) -> float | None:
        self._typicals.append(typical)
        if not self.initialized:
            return None
        seq = list(self._typicals)
        mean = sum(seq) / len(seq)
        dev = sum(abs(x - mean) for x in seq) / len(seq)
        if dev == 0.0:
            return 0.0
        return (typical - mean) / (0.015 * dev)


class MtfCciMacdUtBotBracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    cci_period: PositiveInt = 20
    magic_atr_period: PositiveInt = 5
    magic_atr_coeff: PositiveFloat = 1.0
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    ut_key_value: PositiveFloat = 2.0
    ut_atr_period: PositiveInt = 7
    take_profit_pct: PositiveFloat = 0.005
    stop_loss_pct: PositiveFloat = 0.005
    allow_long: bool = True
    allow_short: bool = False
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfCciMacdUtBotBracketLong(Strategy):
    """CCI MagicTrend + MACD cross + UT Bot ATR trail with percent brackets.

    FMZ index 4099 (Multi-Timeframe-Moving-Average-Crossover-Strategy.md). Executable
    Pine ``period: 1h``; MACD ``request.security`` TF empty → chart 1h (no extra HTF pull).
    Long when UT Bot buy (close crosses above ATR trailing stop), CCI>=0 with close above
    MagicTrend, and MACD line crosses above signal; short symmetric when ``allow_short``.
    Default Pine direction is long-only. Percent TP/SL brackets on open position.
    Source TF 1h → ``1-HOUR-LAST-EXTERNAL`` (no remap).

    Strategy Refactor V3: entries (only when flat) go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). The percent brackets are kept; bracket exits
    latch until flat with nothing pending. When the bracket is missing (e.g. after a
    restart) it is rebuilt from the actual average entry with the preset percentages; a
    position without a strategy position record is closed.
    """

    def __init__(self, config: MtfCciMacdUtBotBracketLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.0001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be at least 0.0001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._cci = _Cci(int(config.cci_period))
        self._magic_tr = _SmaTr(int(config.magic_atr_period))
        self._magic_trend = 0.0
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal))
        self._prev_macd = 0.0
        self._prev_signal = 0.0
        self._ut_atr_values: deque[float] = deque(maxlen=int(config.ut_atr_period))
        self._ut_prev_close: float | None = None
        self._ut_trail = 0.0
        self._prev_close: float | None = None
        self._prev_ut_trail: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._entry_price = 0.0
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.signal_bar_type:
            return
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        in_position = is_long or is_short
        exit_hit = in_position and self._bracket_hit(high=high, low=low, is_long=is_long)
        if exit_hit:
            self._clear_brackets()
            is_long = is_short = False

        long_sig, short_sig = self._advance(bar, trade=True)
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return
        if not is_long and not is_short:
            if long_sig and self.config.allow_long:
                self._enter(OrderSide.BUY, close)
                self._arm_brackets(entry=close, long=True)
            elif short_sig and self.config.allow_short:
                self._enter(OrderSide.SELL, close)
                self._arm_brackets(entry=close, long=False)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        cci_val = self._cci.update(close)
        magic_atr = self._magic_tr.update(high, low, close)
        if cci_val is not None and magic_atr is not None:
            coeff = float(self.config.magic_atr_coeff)
            up_t = low - magic_atr * coeff
            down_t = high + magic_atr * coeff
            prev = self._magic_trend
            if cci_val >= 0.0:
                self._magic_trend = up_t if prev == 0.0 or up_t >= prev else prev
            else:
                self._magic_trend = down_t if prev == 0.0 or down_t <= prev else prev

        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        macd_line = 0.0
        signal_line = 0.0
        if self._macd_fast.initialized and self._macd_slow.initialized:
            macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
            self._macd_signal.update_raw(macd_line)
            if self._macd_signal.initialized:
                signal_line = float(self._macd_signal.value)

        ut_atr = self._update_ut_atr(high, low, close)
        prev_ut = self._prev_ut_trail
        if ut_atr is not None:
            n_loss = float(self.config.ut_key_value) * ut_atr
            prev_trail = self._ut_trail if self._ut_trail != 0.0 else close
            if close > prev_trail and self._prev_close is not None and self._prev_close > prev_trail:
                self._ut_trail = max(prev_trail, close - n_loss)
            elif close > prev_trail:
                self._ut_trail = close - n_loss
            elif close < prev_trail and self._prev_close is not None and self._prev_close < prev_trail:
                self._ut_trail = min(prev_trail, close + n_loss)
            else:
                self._ut_trail = close + n_loss

        long_sig = short_sig = False
        if trade and cci_val is not None and self._macd_signal.initialized and prev_ut is not None:
            tmb = cci_val >= 0.0 and close > self._magic_trend
            tms = cci_val <= 0.0 and close < self._magic_trend
            cross_up = self._prev_signal >= self._prev_macd and signal_line < macd_line
            cross_dn = self._prev_signal <= self._prev_macd and signal_line > macd_line
            buy = self._prev_close is not None and self._prev_close <= prev_ut and close > self._ut_trail
            sell = self._prev_close is not None and self._prev_close >= prev_ut and close < self._ut_trail
            long_sig = buy and tmb and cross_up
            short_sig = sell and tms and cross_dn

        if self._macd_signal.initialized:
            self._prev_macd = macd_line
            self._prev_signal = signal_line
        self._prev_close = close
        self._prev_ut_trail = self._ut_trail
        return long_sig, short_sig

    def _update_ut_atr(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        if self._ut_prev_close is not None:
            tr = max(tr, abs(high - self._ut_prev_close), abs(low - self._ut_prev_close))
        self._ut_prev_close = close
        self._ut_atr_values.append(tr)
        if len(self._ut_atr_values) < self._ut_atr_values.maxlen:
            return None
        return sum(self._ut_atr_values) / len(self._ut_atr_values)

    def _arm_brackets(self, *, entry: float, long: bool) -> None:
        self._entry_price = entry
        tp = float(self.config.take_profit_pct)
        sl = float(self.config.stop_loss_pct)
        if long:
            self._take_profit_price = entry * (1.0 + tp)
            self._stop_price = entry * (1.0 - sl)
        else:
            self._take_profit_price = entry * (1.0 - tp)
            self._stop_price = entry * (1.0 + sl)

    def _bracket_hit(self, *, high: float, low: float, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            # Missing bracket (e.g. restart): rebuild from the actual average entry.
            entry = float(positions[0].avg_px_open)
            if entry <= 0.0:
                return True
            self._arm_brackets(entry=entry, long=is_long)
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._entry_price = 0.0

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._clear_brackets()
        self._exit_pending = False
