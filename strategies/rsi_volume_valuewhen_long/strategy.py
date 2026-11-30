from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, RelativeStrengthIndex, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-volume-valuewhen-long"


class RsiVolumeValuewhenLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    daily_bar_type: BarType
    thirty_min_bar_type: BarType
    weekly_bar_type: BarType
    rsi_length: PositiveInt = 40
    rsi_oversold: PositiveInt = 60
    oversold_bars: PositiveInt = 10
    sma_length: PositiveInt = 13
    sma_cross_max_bars: PositiveInt = 5
    occurrence_1: PositiveInt = 1
    occurrence_2: PositiveInt = 5
    distance_value: PositiveInt = 170
    volume_threshold_1: PositiveFloat = 0.5
    volume_threshold_2: PositiveFloat = 0.4
    volume_threshold_3: PositiveFloat = 0.62
    atr_small: PositiveInt = 5
    atr_big: PositiveInt = 14
    atr_filter_low_pct: PositiveFloat = 0.41
    atr_filter_high_pct: PositiveFloat = 0.47
    stop_loss_pct: PositiveFloat = 3.0
    take_profit_pct: PositiveFloat = 2.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RsiVolumeValuewhenLong(Strategy):
    """Multi-timeframe RSI oversold + volume ValueWhen long bracket.

    FMZ index 3663 (基于量价指标的多空平衡交易策略Volume-Price-Indicator-Balanced-Trading-Strategy.md).
    Executable Pine long-only: RSI oversold window, multi-TF volume ratios, SMA13 breakout
    recency, ValueWhen close change, ATR band filter, and candle-color gate. Bracket SL/TP
    percent exits. Source TF 1h; daily/30m/weekly bars subscribed; Pine 39m volume remapped
    to 1-HOUR bar offsets (30→20, 55→36, 7→5, 3→2). Pine absolute ATR 123/140 converted to
    ``atr_filter_low_pct`` / ``atr_filter_high_pct`` of close.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing (``order_fraction``) replaces
    the balance-based ``notional_fraction``; the source percent stop/target levels are
    rebuilt from the average fill after a restart, run before the pending-order check and
    latch reduce-only closes until flat.
    """

    def __init__(self, config: RsiVolumeValuewhenLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.daily_bar_type = config.daily_bar_type
        self.thirty_min_bar_type = config.thirty_min_bar_type
        self.weekly_bar_type = config.weekly_bar_type
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._sma = SimpleMovingAverage(int(config.sma_length))
        self._atr15 = AverageTrueRange(15)
        self._atr_small_30 = AverageTrueRange(int(config.atr_small))
        self._atr_big_30 = AverageTrueRange(int(config.atr_big))
        self._rsi_history: deque[float] = deque(maxlen=int(config.oversold_bars) + 5)
        self._bars_since_rsi_os = 999
        self._bars_since_above_sma = 999
        self._daily_volumes: deque[float] = deque(maxlen=120)
        self._hour_volumes: deque[float] = deque(maxlen=40)
        self._daily_bars: deque[tuple[float, float]] = deque(maxlen=5)
        self._weekly_bars: deque[tuple[float, float]] = deque(maxlen=3)
        self._hour_bars: deque[tuple[float, float]] = deque(maxlen=5)
        self._vw_occurrences: deque[float] = deque(maxlen=int(config.occurrence_2) + 2)
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        warmup_start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        for bar_type in (
            self.signal_bar_type,
            self.daily_bar_type,
            self.thirty_min_bar_type,
            self.weekly_bar_type,
        ):
            self.request_bars(bar_type, start=warmup_start)
            self.subscribe_bars(bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            self._feed_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            if isinstance(bar, Bar):
                self._feed_bar(bar, trade=False)
            return
        buy_sig = self._feed_bar(bar, trade=True)
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        # Risk exits run before the pending-order check.
        if self._exit_pending or (in_position and self._exit_hit(bar, long=is_long)):
            self._latch_exit(in_position)
            return
        if self._has_pending():
            return

        if buy_sig and not in_position:
            sl = float(self.config.stop_loss_pct) / 100.0
            tp = float(self.config.take_profit_pct) / 100.0
            self._stop_price = close * (1.0 - sl)
            self._take_profit_price = close * (1.0 + tp)
            self._enter(OrderSide.BUY, close)

    def _feed_bar(self, bar: Bar, trade: bool) -> bool:
        if bar.bar_type == self.daily_bar_type:
            vol = bar.volume.as_double()
            self._daily_volumes.append(vol)
            self._daily_bars.append((bar.open.as_double(), bar.close.as_double()))
            return False
        if bar.bar_type == self.thirty_min_bar_type:
            self._atr_small_30.handle_bar(bar)
            self._atr_big_30.handle_bar(bar)
            return False
        if bar.bar_type == self.weekly_bar_type:
            self._weekly_bars.append((bar.open.as_double(), bar.close.as_double()))
            return False
        if bar.bar_type != self.signal_bar_type:
            return False

        close = bar.close.as_double()
        self._rsi.update_raw(close)
        self._sma.update_raw(close)
        self._atr15.handle_bar(bar)
        self._hour_volumes.append(bar.volume.as_double())
        self._hour_bars.append((bar.open.as_double(), bar.close.as_double()))

        if self._rsi.initialized:
            rsi_val = float(self._rsi.value)
            self._rsi_history.append(rsi_val)
            if rsi_val <= float(self.config.rsi_oversold):
                self._bars_since_rsi_os = 0
            else:
                self._bars_since_rsi_os += 1

        if self._sma.initialized:
            sma_val = float(self._sma.value)
            if close > sma_val:
                self._bars_since_above_sma = 0
                self._vw_occurrences.append(close)
            else:
                self._bars_since_above_sma += 1

        if not trade or not self._rsi.initialized or not self._sma.initialized or not self._atr15.initialized:
            return False
        if not self._atr_small_30.initialized or not self._atr_big_30.initialized:
            return False

        was_over_sold = self._bars_since_rsi_os <= int(self.config.oversold_bars)
        num_candles_ok = self._bars_since_above_sma < int(self.config.sma_cross_max_bars)

        prev_change_ok = False
        occ = list(self._vw_occurrences)
        if len(occ) >= int(self.config.occurrence_2):
            idx1 = int(self.config.occurrence_1) - 1
            idx2 = int(self.config.occurrence_2) - 1
            prev_close = occ[-(idx1 + 1)]
            prev_far = occ[-(idx2 + 1)]
            prev_change_ok = (prev_far - prev_close) > float(self.config.distance_value)

        atr_val = float(self._atr15.value)
        atr_pct = atr_val / close if close > 0.0 else 0.0
        atr_filter = (
            atr_pct < float(self.config.atr_filter_low_pct) / 100.0
            or atr_pct > float(self.config.atr_filter_high_pct) / 100.0
        )

        atr30_ok = float(self._atr_small_30.value) < float(self._atr_big_30.value)

        first_color = self._first_candle_color()
        volume_ok = self._volume_condition()

        return (
            volume_ok
            and atr_filter
            and first_color == 0
            and was_over_sold
            and prev_change_ok
            and atr30_ok
            and num_candles_ok
        )

    def _first_candle_color(self) -> int:
        color1 = 0
        if len(self._daily_bars) >= 3:
            _, c2 = self._daily_bars[-3]
            o1, _ = self._daily_bars[-2]
            color1 = 1 if c2 > o1 else 0
        color2 = 0
        if len(self._hour_bars) >= 3:
            o0, _ = self._hour_bars[-1]
            _, c2 = self._hour_bars[-3]
            color2 = 1 if c2 > o0 else 0
        color3 = 0
        if len(self._weekly_bars) >= 2:
            o1, c1 = self._weekly_bars[-2]
            color3 = 1 if c1 > o1 else 0
        combined = color1 + color2
        return 1 if combined > color3 else 0

    def _volume_condition(self) -> bool:
        if len(self._daily_volumes) < 111:
            return False
        d = list(self._daily_volumes)
        v90 = d[-91]
        v49 = d[-50]
        v110 = d[-111]
        if v49 <= 0.0:
            return False
        daily_ok = (
            v90 > float(self.config.volume_threshold_1) * v49
            and v110 > float(self.config.volume_threshold_3) * v49
        )
        if len(self._hour_volumes) < 37:
            return False
        h = list(self._hour_volumes)
        v20 = h[-21]
        v36 = h[-37]
        v5 = h[-6]
        v2 = h[-3]
        if v36 <= 0.0 or h[-4] <= 0.0:
            return False
        hour_ok = (
            v20 > float(self.config.volume_threshold_2) * v36
            and v5 > float(self.config.volume_threshold_2) * h[-4]
        )
        return daily_ok and hour_ok

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _exit_hit(self, bar: Bar, *, long: bool) -> bool:
        """Source stop/target; levels are rebuilt from the average fill after a restart."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not long or not positions:
            # A net position this long-only strategy has no record of is closed, never held.
            return True
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            entry = float(positions[0].avg_px_open)
            if entry <= 0.0:
                return True
            self._stop_price = entry * (1.0 - float(self.config.stop_loss_pct) / 100.0)
            self._take_profit_price = entry * (1.0 + float(self.config.take_profit_pct) / 100.0)
        return (
            bar.low.as_double() <= self._stop_price
            or bar.high.as_double() >= self._take_profit_price
        )

    def _latch_exit(self, in_position: bool) -> None:
        """Cancel orders and keep closing until actually flat with nothing pending."""
        self._exit_pending = True
        self._stop_price = self._take_profit_price = 0.0
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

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
        for bar_type in (
            self.signal_bar_type,
            self.daily_bar_type,
            self.thirty_min_bar_type,
            self.weekly_bar_type,
        ):
            self.unsubscribe_bars(bar_type)

    def on_reset(self) -> None:
        self._rsi.reset()
        self._sma.reset()
        self._atr15.reset()
        self._atr_small_30.reset()
        self._atr_big_30.reset()
        self._rsi_history.clear()
        self._bars_since_rsi_os = 999
        self._bars_since_above_sma = 999
        self._daily_volumes.clear()
        self._hour_volumes.clear()
        self._daily_bars.clear()
        self._weekly_bars.clear()
        self._hour_bars.clear()
        self._vw_occurrences.clear()
        self._stop_price = self._take_profit_price = 0.0
        self._exit_pending = False
