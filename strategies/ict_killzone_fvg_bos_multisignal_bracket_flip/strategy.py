from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ict-killzone-fvg-bos-multisignal-bracket-flip"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


class IctKillzoneFvgBosMultisignalBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf_bar_spec: str = "1-HOUR-LAST-EXTERNAL"
    ema_length: PositiveInt = 200
    rsi_length: PositiveInt = 14
    rsi_upper: PositiveInt = 60
    rsi_lower: PositiveInt = 40
    stoch_length_k: PositiveInt = 14
    stoch_length_d: PositiveInt = 3
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    htf_ema_length: PositiveInt = 200
    fvg_lookback_bars: PositiveInt = 2
    killzone_start_minutes: PositiveInt = 7 * 60
    killzone_end_minutes: PositiveInt = 10 * 60
    stop_loss_pct: PositiveFloat = 0.005
    take_profit_pct: PositiveFloat = 0.01
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class IctKillzoneFvgBosMultisignalBracketFlip(Strategy):
    """ICT kill-zone FVG/BOS with RSI, stochastic, MACD, and HTF EMA bias.

    FMZ index 4029 (Multi-Period-Dynamic-Signal-Integration-ICT-Smart-Structure-Breakthrough-Strategy.md).
    Long when kill-zone session, bullish HTF bias, bullish FVG, BOS up, RSI above upper band,
    stochastic K above D, MACD above signal, and price above LTF EMA200; short mirrored.
    Brackets at entry average with percent stop/take-profit. Source ``period: 2d`` (Binance has no
    2d) → ``1-DAY-LAST-EXTERNAL``; HTF bias ``60`` → native ``1-HOUR`` feed. Session hours
  treated as UTC per Pine literals.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. Brackets (``stop_loss_pct``/``take_profit_pct`` are
    fractions) are rebuilt every signal bar from the actual average entry price
    (``avg_px_open``), so they survive a restart. A stop breach, or a net position without
    a strategy position record, cancels open orders and latches reduce-only closes until
    actually flat with nothing pending. A reversal closes first and opens only after
    ``on_position_closed`` proves the account flat with no pending orders.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, avg-fill brackets,
    close-then-open flip and exit latch.
    """

    def __init__(self, config: IctKillzoneFvgBosMultisignalBracketFlipConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.0001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct is a fraction: at least 0.0001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.htf_bar_type = _derive_bar_type(config.instrument_id, config.htf_bar_spec)
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal))
        self._htf_ema = ExponentialMovingAverage(int(config.htf_ema_length))
        stoch_d = int(config.stoch_length_d)
        self._stoch_d = SimpleMovingAverage(stoch_d)
        self._highs: deque[float] = deque(maxlen=int(config.stoch_length_k) + 2)
        self._lows: deque[float] = deque(maxlen=int(config.stoch_length_k) + 2)
        self._closes: deque[float] = deque(maxlen=int(config.stoch_length_k) + 2)
        self._k_history: deque[float] = deque(maxlen=stoch_d + 1)
        self._bar_highs: deque[float] = deque(maxlen=4)
        self._bar_lows: deque[float] = deque(maxlen=4)
        self._last_pivot_high: float | None = None
        self._last_pivot_low: float | None = None
        self._htf_close: float | None = None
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
        self.request_bars(self.htf_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.htf_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.htf_bar_type:
            self._advance_htf(data)
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.htf_bar_type:
            self._advance_htf(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return

        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        exit_kind = self._bracket_exit_kind(high, low, is_long=is_long) if in_position else None
        if self._exit_pending or exit_kind == "STOP":
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        elif exit_kind == "TAKE_PROFIT":
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if signals is None or self._has_pending():
            return

        close = bar.close.as_double()
        side: OrderSide | None = None
        if signals["long"] and not is_long:
            side = OrderSide.BUY
        elif signals["short"] and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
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

    def _bracket_exit_kind(self, high: float, low: float, *, is_long: bool) -> str | None:
        """Return STOP/TAKE_PROFIT from brackets rebuilt on the actual average entry."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or float(positions[0].avg_px_open) <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return "STOP"
        entry = float(positions[0].avg_px_open)
        sl = float(self.config.stop_loss_pct) * 100.0
        tp = float(self.config.take_profit_pct) * 100.0
        if is_long:
            if low * 100.0 <= entry * (100.0 - sl):
                return "STOP"
            return "TAKE_PROFIT" if high * 100.0 >= entry * (100.0 + tp) else None
        if high * 100.0 >= entry * (100.0 + sl):
            return "STOP"
        return "TAKE_PROFIT" if low * 100.0 <= entry * (100.0 - tp) else None

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance_htf(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self._htf_ema.update_raw(close)
        if self._htf_ema.initialized:
            self._htf_close = close

    def _stoch_k(self) -> float | None:
        length = int(self.config.stoch_length_k)
        if len(self._highs) < length:
            return None
        highs = list(self._highs)[-length:]
        lows = list(self._lows)[-length:]
        close = self._closes[-1]
        hh = max(highs)
        ll = min(lows)
        if hh == ll:
            return 50.0
        return 100.0 * (close - ll) / (hh - ll)

    def _in_killzone(self, bar: Bar) -> bool:
        dt = datetime.fromtimestamp(bar.ts_event / 1e9, tz=timezone.utc)
        minutes = dt.hour * 60 + dt.minute
        start = int(self.config.killzone_start_minutes)
        end = int(self.config.killzone_end_minutes)
        return start <= minutes < end

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        self._ema.update_raw(close)
        self._rsi.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)

        prev_highs = list(self._bar_highs)
        prev_lows = list(self._bar_lows)
        self._bar_highs.append(high)
        self._bar_lows.append(low)

        if len(prev_highs) >= 2:
            h0, h1, h2 = high, prev_highs[-1], prev_highs[-2]
            l0, l1, l2 = low, prev_lows[-1], prev_lows[-2]
            if h1 > h2 and h1 > h0:
                self._last_pivot_high = h1
            if l1 < l2 and l1 < l0:
                self._last_pivot_low = l1

        if not all(
            x.initialized
            for x in (self._ema, self._rsi, self._macd_fast, self._macd_slow)
        ):
            return None

        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            return None

        k_val = self._stoch_k()
        if k_val is None:
            return None
        self._k_history.append(k_val)
        self._stoch_d.update_raw(k_val)
        if not self._stoch_d.initialized:
            return None

        if not trade:
            return None
        if self._htf_close is None or not self._htf_ema.initialized:
            return None

        lookback = int(self.config.fvg_lookback_bars)
        highs = list(self._bar_highs)
        lows = list(self._bar_lows)
        bull_fvg = bear_fvg = False
        if len(highs) > lookback and len(lows) > lookback:
            bull_fvg = highs[-lookback - 1] < low
            bear_fvg = lows[-lookback - 1] > high

        bos_up = self._last_pivot_high is not None and close > self._last_pivot_high
        bos_down = self._last_pivot_low is not None and close < self._last_pivot_low
        htf_ema = float(self._htf_ema.value)
        is_bull_htf = self._htf_close > htf_ema
        is_bear_htf = self._htf_close < htf_ema
        rsi_val = float(self._rsi.value)
        k_value = k_val
        d_value = float(self._stoch_d.value)
        signal_line = float(self._macd_signal.value)
        ema_val = float(self._ema.value)
        in_zone = self._in_killzone(bar)

        long_cond = (
            in_zone
            and is_bull_htf
            and bull_fvg
            and bos_up
            and rsi_val > float(self.config.rsi_upper)
            and k_value > d_value
            and macd_line > signal_line
            and close > ema_val
        )
        short_cond = (
            in_zone
            and is_bear_htf
            and bear_fvg
            and bos_down
            and rsi_val < float(self.config.rsi_lower)
            and k_value < d_value
            and macd_line < signal_line
            and close < ema_val
        )
        return {"long": long_cond, "short": short_cond}

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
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
        self.unsubscribe_bars(self.htf_bar_type)
