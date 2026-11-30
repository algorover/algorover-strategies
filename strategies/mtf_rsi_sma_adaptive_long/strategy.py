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
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "mtf-rsi-sma-adaptive-long"


class MtfRsiSmaAdaptiveLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 18
    rsi_sma_period: PositiveInt = 50
    atr_length: PositiveInt = 14
    atr_multiplier: PositiveFloat = 2.5
    take_profit_atr_pct: PositiveFloat = 5.0
    vol_avg_length: PositiveInt = 20
    vol_multiplier: PositiveFloat = 1.2
    breakout_lookback: PositiveInt = 5
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfRsiSmaAdaptiveLong(Strategy):
    """Adaptive RSI-SMA crossover long with ATR bracket and signal exit.

    FMZ index 4027 (Multi-Timeframe-RSI-SMA-Dynamic-Crossover-Adaptive-Trading-System.md).
    Pine 1-hour preset params: RSI 18, RSI-SMA 50, ATR mult 2.5, TP ATR*pct 5%, vol 1.2x.
    Long entry on RSI cross above RSI-SMA with trend/volume/breakout filters; exit on cross
    under or 5-bar low break. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    One long position, entered only when flat with no open or in-flight order. Opening
    orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (``order_fraction`` 0.3 at leverage 1 replaces the source
    ``notional_fraction`` 0.3). The ATR brackets are stored only once the entry is
    submitted; a bracket hit cancels open orders and latches reduce-only closing until
    flat with nothing pending. The ATR stop distance is not a preset constant, so a
    position without recorded bracket state (restart, or no strategy position record)
    is closed through the same latch rather than held unprotected.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, exit latch, restart
    protection.
    """

    def __init__(self, config: MtfRsiSmaAdaptiveLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.atr_multiplier < 0.1:
            raise ValueError("atr_multiplier (the ATR stop distance) must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = RelativeStrengthIndex(int(config.rsi_period), MovingAverageType.WILDER)
        self._rsi_values: deque[float] = deque(maxlen=int(config.rsi_sma_period))
        self._atr = AverageTrueRange(int(config.atr_length))
        self._ema_fast = ExponentialMovingAverage(int(config.rsi_sma_period * 0.7))
        self._ema_slow = ExponentialMovingAverage(int(config.rsi_sma_period * 2))
        self._vols: deque[float] = deque(maxlen=int(config.vol_avg_length))
        self._highs: deque[float] = deque(maxlen=int(config.breakout_lookback) + 1)
        self._lows: deque[float] = deque(maxlen=int(config.breakout_lookback) + 1)
        self._prev_rsi: float | None = None
        self._prev_rsi_sma: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        signals = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        bracket_hit = in_position and (not is_long or self._bracket_hit(high=high, low=low))
        if self._exit_pending or bracket_hit:
            if self._latch_exit(in_position):
                return
            is_long = in_position = False

        if signals is None:
            return
        entry_sig, exit_sig = signals

        if exit_sig and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
            return

        if in_position or self._has_pending() or not self._atr.initialized:
            return

        close = bar.close.as_double()
        if entry_sig:
            dynamic_atr = float(self._atr.value) * float(self.config.atr_multiplier)
            tp_offset = dynamic_atr * (float(self.config.take_profit_atr_pct) / 100.0)
            self._enter(OrderSide.BUY, close, close - dynamic_atr, close + tp_offset)

    def on_position_closed(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._clear_brackets()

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
        self._clear_brackets()
        return False

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        o = bar.open.as_double()
        h = bar.high.as_double()
        l = bar.low.as_double()
        c = bar.close.as_double()
        vol = bar.volume.as_double()

        self._rsi.update_raw(c)
        self._atr.handle_bar(bar)
        self._ema_fast.update_raw(c)
        self._ema_slow.update_raw(c)
        self._vols.appendleft(vol)

        lb = int(self.config.breakout_lookback)
        breakout_high = max(list(self._highs)[:lb]) if len(self._highs) >= lb else None
        breakdown_low = min(list(self._lows)[:lb]) if len(self._lows) >= lb else None
        self._highs.appendleft(h)
        self._lows.appendleft(l)

        if not self._rsi.initialized:
            return None

        rsi_val = float(self._rsi.value) * 100.0
        self._rsi_values.append(rsi_val)
        if len(self._rsi_values) < int(self.config.rsi_sma_period):
            return None

        rsi_sma = sum(self._rsi_values) / len(self._rsi_values)
        prev_rsi = self._prev_rsi
        prev_sma = self._prev_rsi_sma
        self._prev_rsi = rsi_val
        self._prev_rsi_sma = rsi_sma

        if not trade or prev_rsi is None or prev_sma is None:
            return None

        avg_vol = sum(self._vols) / len(self._vols) if self._vols else 0.0
        min_vol = avg_vol * float(self.config.vol_multiplier)
        trend_up = float(self._ema_fast.value) > float(self._ema_slow.value)
        cross_up = prev_rsi <= prev_sma and rsi_val > rsi_sma
        cross_dn = prev_rsi >= prev_sma and rsi_val < rsi_sma

        entry = (
            cross_up
            and vol > min_vol
            and trend_up
            and c > o
            and breakout_high is not None
            and c > breakout_high
        )
        exit_sig = cross_dn or (breakdown_low is not None and c < breakdown_low)
        return entry, exit_sig

    def _bracket_hit(self, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            # No recorded ATR bracket (restart or foreign position): exit, never hold unprotected.
            return True
        return low <= self._stop_price or high >= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, stop: float, take_profit: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self._stop_price = stop
        self._take_profit_price = take_profit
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
        self._rsi.reset()
        self._atr.reset()
        self._ema_fast.reset()
        self._ema_slow.reset()
        self._rsi_values.clear()
        self._vols.clear()
        self._highs.clear()
        self._lows.clear()
        self._prev_rsi = None
        self._prev_rsi_sma = None
        self._clear_brackets()
        self._exit_pending = False
