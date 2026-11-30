from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from nautilus_trader.indicators import (
    AverageTrueRange,
    MovingAverageType,
    RelativeStrengthIndex,
    SimpleMovingAverage,
)
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class CciRsiBbMeanReversionConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: float = 0.3
    max_equivalent_leverage: float = 10.0
    max_total_exposure_fraction: float = 1.0
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_std: PositiveFloat = 2.0
    rsi_length: PositiveInt = 14
    rsi_ma_length: PositiveInt = 5
    cci_length: PositiveInt = 20
    swing_length: PositiveInt = 5
    entry_distance: PositiveInt = 3
    exit_1_reward: PositiveFloat = 1.0
    exit_2_reward: PositiveFloat = 1.5
    trail_r_multiple: PositiveFloat = 0.5
    drawdown_atr_multiple: PositiveFloat = 2.0
    order_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 90


class CciRsiBbMeanReversion(Strategy):
    """Bollinger, RSI, and CCI mean-reversion entries with bracket exits.

    FMZ index 3216 (Mean-Reversion-Line-Strategy.md). Executable Pine combines
    BB proximity, delayed RSI/CCI crosses, and SMA(5) confirmation before
    entries; manages swing stop, ATR drawdown stop, reward targets, and trailing
    stop after the first target. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Deviation: Pine risk-sized qty and partial limit legs are replaced by
    ``notional_fraction`` and full close at stop/target/trailing levels.

    Changelog 2026-08-13: Pine ``rsi()`` / ``atr()`` use Wilder smoothing —
    set ``ma_type=WILDER`` on RSI and ATR.
    """

    def __init__(self, config: CciRsiBbMeanReversionConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        wilder = MovingAverageType.WILDER
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=wilder)
        self._atr = AverageTrueRange(int(config.cci_length), ma_type=wilder)
        self._ma5 = SimpleMovingAverage(int(config.swing_length))
        self._closes: deque[float] = deque(maxlen=int(config.bb_length) + 5)
        self._highs: deque[float] = deque(maxlen=int(config.swing_length))
        self._lows: deque[float] = deque(maxlen=int(config.swing_length))
        self._upper_bb: deque[float] = deque(maxlen=3)
        self._lower_bb: deque[float] = deque(maxlen=3)
        self._rsi_values: deque[float] = deque(maxlen=int(config.rsi_ma_length) + 3)
        self._rsi_sell_flags: deque[int] = deque(maxlen=2)
        self._rsi_buy_flags: deque[int] = deque(maxlen=2)
        self._cci_sell_flags: deque[int] = deque(maxlen=2)
        self._cci_buy_flags: deque[int] = deque(maxlen=2)
        self._prev_rsi = 0.0
        self._prev_rsi_ma = 0.0
        self._prev_cci = 0.0
        self._cci_ready = False
        self._cci_sell = False
        self._cci_buy = False
        self._bar_count_short = 0
        self._bar_count_long = 0
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._exit_1_price = 0.0
        self._exit_2_price = 0.0
        self._trail_price = 0.0
        self._hold_extreme = 0.0
        self._tp1_hit = False
        self._tick = 0.01

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self._tick = float(self.instrument.price_increment)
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

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if (is_long or is_short) and not self._has_pending():
            self._manage_exits(close, high, low, is_long, is_short)

        if self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long or is_short:
            return

        if signals["long_entry"]:
            self._open(OrderSide.BUY, close, signals["swing_low"])
        elif signals["short_entry"]:
            self._open(OrderSide.SELL, close, signals["swing_high"])

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        self._rsi.update_raw(close)
        self._atr.handle_bar(bar)
        self._ma5.update_raw(close)

        if len(self._closes) < int(self.config.bb_length):
            return None
        window = list(self._closes)[-int(self.config.bb_length) :]
        mid = sum(window) / len(window)
        variance = sum((v - mid) ** 2 for v in window) / len(window)
        std = variance**0.5
        upper = mid + float(self.config.bb_std) * std
        lower = mid - float(self.config.bb_std) * std
        self._upper_bb.append(upper)
        self._lower_bb.append(lower)

        if not (self._rsi.initialized and self._atr.initialized and self._ma5.initialized):
            return None
        if len(self._upper_bb) < 3 or len(self._highs) < int(self.config.swing_length):
            return None

        rsi_val = float(self._rsi.value)
        self._rsi_values.append(rsi_val)
        if len(self._rsi_values) < int(self.config.rsi_ma_length):
            return None
        rsi_ma = sum(list(self._rsi_values)[-int(self.config.rsi_ma_length) :]) / int(
            self.config.rsi_ma_length,
        )
        cci_val = self._cci(close)
        if cci_val is None:
            return None

        rsi_cross_up = crossed_over(self._prev_rsi, self._prev_rsi_ma, rsi_val, rsi_ma)
        rsi_cross_down = crossed_under(self._prev_rsi, self._prev_rsi_ma, rsi_val, rsi_ma)
        cci_cross_up = crossed_over(self._prev_cci, -100.0, cci_val, -100.0)
        cci_cross_down = crossed_under(self._prev_cci, 100.0, cci_val, 100.0)
        self._rsi_sell_flags.append(1 if rsi_cross_down else 0)
        self._rsi_buy_flags.append(1 if rsi_cross_up else 0)
        self._cci_sell_flags.append(1 if cci_cross_down else 0)
        self._cci_buy_flags.append(1 if cci_cross_up else 0)
        self._prev_rsi = rsi_val
        self._prev_rsi_ma = rsi_ma
        self._prev_cci = cci_val

        current_high = max(self._highs)
        current_low = min(self._lows)
        current_ma = float(self._ma5.value)
        upper_low = min(self._upper_bb)
        lower_high = max(self._lower_bb)

        t_sell_rsi = len(self._rsi_sell_flags) == 2 and sum(self._rsi_sell_flags) == 1
        t_sell_cci = len(self._cci_sell_flags) == 2 and sum(self._cci_sell_flags) == 1
        t_buy_rsi = len(self._rsi_buy_flags) == 2 and sum(self._rsi_buy_flags) == 1
        t_buy_cci = len(self._cci_buy_flags) == 2 and sum(self._cci_buy_flags) == 1

        flat = not self.portfolio.is_net_long(self.config.instrument_id) and not self.portfolio.is_net_short(
            self.config.instrument_id,
        )

        if t_sell_rsi and t_sell_cci and current_high >= upper_low:
            self._cci_sell = True
            self._bar_count_short = 0
        if t_buy_rsi and t_buy_cci and current_low <= lower_high:
            self._cci_buy = True
            self._bar_count_long = 0

        if self._cci_sell and flat:
            self._bar_count_short += 1
        if self._cci_buy and flat:
            self._bar_count_long += 1

        long_entry = False
        short_entry = False
        if (
            self._cci_buy
            and self._bar_count_long <= int(self.config.entry_distance)
            and close >= current_ma
            and flat
        ):
            long_entry = True
            self._cci_buy = False
            self._bar_count_long = 0
        if (
            self._cci_sell
            and self._bar_count_short <= int(self.config.entry_distance)
            and close <= current_ma
            and flat
        ):
            short_entry = True
            self._cci_sell = False
            self._bar_count_short = 0

        if long_entry and short_entry:
            long_entry = short_entry = False

        if not trade:
            return None
        return {
            "long_entry": long_entry,
            "short_entry": short_entry,
            "swing_low": current_low - self._tick,
            "swing_high": current_high + self._tick,
        }

    def _cci(self, close: float) -> float | None:
        if len(self._closes) < int(self.config.cci_length):
            return None
        window = list(self._closes)[-int(self.config.cci_length) :]
        sma = sum(window) / len(window)
        mad = sum(abs(v - sma) for v in window) / len(window)
        if mad == 0.0:
            return 0.0
        return (close - sma) / (0.015 * mad)

    def _open(self, side: OrderSide, price: float, stop_anchor: float) -> None:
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
        self._stop_price = float(stop_anchor)
        risk = abs(price - self._stop_price)
        if side == OrderSide.BUY:
            self._exit_1_price = price + risk * float(self.config.exit_1_reward)
            self._exit_2_price = price + risk * float(self.config.exit_2_reward)
        else:
            self._exit_1_price = price - risk * float(self.config.exit_1_reward)
            self._exit_2_price = price - risk * float(self.config.exit_2_reward)
        self._trail_price = 0.0
        self._hold_extreme = 0.0
        self._tp1_hit = False
        self._cci_buy = False
        self._cci_sell = False
        self._bar_count_long = 0
        self._bar_count_short = 0

    def _manage_exits(
        self,
        close: float,
        high: float,
        low: float,
        is_long: bool,
        is_short: bool,
    ) -> None:
        atr = float(self._atr.value)
        drawdown_stop = float(self.config.drawdown_atr_multiple) * atr
        if is_long:
            if close < self._stop_price or close < self._entry_price - drawdown_stop:
                self._flat()
                return
            if not self._tp1_hit and high >= self._exit_1_price:
                self._tp1_hit = True
                self._hold_extreme = high
                self._trail_price = high - abs(self._entry_price - self._stop_price) * float(
                    self.config.trail_r_multiple,
                )
            elif self._tp1_hit:
                if high > self._hold_extreme:
                    self._hold_extreme = high
                    self._trail_price = self._hold_extreme - abs(self._entry_price - self._stop_price) * float(
                        self.config.trail_r_multiple,
                    )
                if close < self._trail_price:
                    self._flat()
                    return
            if high >= self._exit_2_price:
                self._flat()
        elif is_short:
            if close > self._stop_price or close > self._entry_price + drawdown_stop:
                self._flat()
                return
            if not self._tp1_hit and low <= self._exit_1_price:
                self._tp1_hit = True
                self._hold_extreme = low
                self._trail_price = low + abs(self._entry_price - self._stop_price) * float(
                    self.config.trail_r_multiple,
                )
            elif self._tp1_hit:
                if low < self._hold_extreme:
                    self._hold_extreme = low
                    self._trail_price = self._hold_extreme + abs(self._entry_price - self._stop_price) * float(
                        self.config.trail_r_multiple,
                    )
                if close > self._trail_price:
                    self._flat()
                    return
            if low <= self._exit_2_price:
                self._flat()

    def _flat(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._tp1_hit = False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float, *, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        assert self.instrument is not None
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
                strategy_size_multiplier=strategy_size_multiplier,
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
                strategy_slug="cci-rsi-bb-mean-reversion", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="cci-rsi-bb-mean-reversion", instrument_id=str(self.config.instrument_id),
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
        self._rsi.reset()
        self._atr.reset()
        self._ma5.reset()
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._upper_bb.clear()
        self._lower_bb.clear()
        self._rsi_values.clear()
        self._rsi_sell_flags.clear()
        self._rsi_buy_flags.clear()
        self._cci_sell_flags.clear()
        self._cci_buy_flags.clear()
        self._flat()
