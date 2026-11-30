from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import (
    MovingAverageType,
    RelativeStrengthIndex,
    SimpleMovingAverage,
)
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def population_stdev(values: list[float]) -> float:
    mean = sum(values) / len(values)
    variance = sum((v - mean) ** 2 for v in values) / len(values)
    return sqrt(variance)


def buy_sell_volume(high: float, low: float, close: float, volume: float) -> tuple[float, float]:
    if high == low:
        return 0.0, 0.0
    buy_vol = volume * (close - low) / (high - low)
    sell_vol = volume * (high - close) / (high - low)
    return buy_vol, sell_vol


STRATEGY_SLUG = "ma-vol-bb-rsi-long"


class MaVolBbRsiLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_fast: PositiveInt = 3
    ma_mid: PositiveInt = 20
    ma_slow: PositiveInt = 60
    rsi_period: PositiveInt = 14
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    bb_mult_inner: PositiveFloat = 1.5
    daily_vol_length: PositiveInt = 50
    weekly_vol_length: PositiveInt = 10
    rsi_max: PositiveFloat = 70.0
    take_profit_pct: PositiveFloat = 0.05
    stop_loss_pct: PositiveFloat = 0.10
    trail_min_profit_pct: PositiveFloat = 0.002
    trail_level_1: PositiveFloat = 0.999
    trail_level_2: PositiveFloat = 0.997
    trail_level_3: PositiveFloat = 0.995
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MaVolBbRsiLong(Strategy):
    """Dual-MA volume-filter Bollinger long with trailing exits.

    FMZ index 3665 (Quantitative-Trading-Dual-Moving-Average-Strategy.md). Enter long
    when ``close > Supper`` (basis + 1.5σ), buy volume exceeds sell volume and daily
    average volume, ``close > ma3``, ``ma20 > ma60``, and ``rsi < 70``. Exit on 5%
    take-profit, tiered trail from current-bar high, or 10% stop below entry. Source
    ``period: 1m`` → ``1-MINUTE-LAST-EXTERNAL``. The legacy ``notional_fraction``
    replaced Pine ``0.1`` fixed qty.

    Changelog 2026-08-17: initial port; Pine absolute stop expression interpreted as
    ``close < avg * 0.9`` (10% stop); trail tiers use current-bar high like Pine
    ``valuewhen(imInATrade, high, 0)``.

    Strategy Refactor V3: opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (legacy
    ``notional_fraction`` 0.30 maps to ``order_fraction`` 0.30 at venue leverage 1).
    Take-profit, trail and the 10% stop are measured from the actual average entry
    price of the cached position (restart-safe) instead of the signal close. The
    stop (or a position without a strategy position record) cancels open orders and
    closes reduce-only through a persistent latch until actually flat with nothing
    pending; take-profit and trail exits close reduce-only. No entry is submitted on
    a bar that submitted an exit.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, avg-fill exits, exit
    latch; no same-bar re-entry after an exit.
    """

    def __init__(self, config: MaVolBbRsiLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be at least 0.001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ma3 = SimpleMovingAverage(int(config.ma_fast))
        self._ma20 = SimpleMovingAverage(int(config.ma_mid))
        self._ma60 = SimpleMovingAverage(int(config.ma_slow))
        self._rsi = RelativeStrengthIndex(int(config.rsi_period), ma_type=MovingAverageType.WILDER)
        self._daily_vol = SimpleMovingAverage(int(config.daily_vol_length))
        self._weekly_vol = SimpleMovingAverage(int(config.weekly_vol_length))
        self._bb_basis = SimpleMovingAverage(int(config.bb_length))
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._exit_pending = False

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
        if self._exit_pending:
            trade_id = self.config.instrument_id
            in_position = self.portfolio.is_net_long(trade_id) or self.portfolio.is_net_short(trade_id)
            if self._latch_exit(in_position):
                return
        if self._has_pending():
            return
        signals = self._advance(bar, trade=True)
        if signals is None:
            return
        self._trade(bar, signals["long_entry"])

    def _trade(self, bar: Bar, entry_signal: bool) -> None:
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        if in_position:
            entry = self._average_entry() if is_long else None
            if entry is None or self._stop_hit(close, entry):
                self._latch_exit(True)
            elif self._should_exit(close, bar.high.as_double(), entry):
                self.close_all_positions(trade_id, reduce_only=True)
            return
        if entry_signal:
            self._enter(close)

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

    def _average_entry(self) -> float | None:
        """Actual average fill of the strategy position; restart-safe (read from cache)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, close: float, entry: float) -> bool:
        """Source close-based stop below the actual average entry, scaled by 100."""
        return close * 100.0 < entry * (100.0 - float(self.config.stop_loss_pct) * 100.0)

    def _advance(self, bar: Bar, *, trade: bool):
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()

        self._ma3.update_raw(close)
        self._ma20.update_raw(close)
        self._ma60.update_raw(close)
        self._rsi.update_raw(close)
        self._daily_vol.update_raw(volume)
        self._weekly_vol.update_raw(volume)
        self._bb_basis.update_raw(close)
        self._closes.append(close)

        if (
            not self._ma3.initialized
            or not self._ma20.initialized
            or not self._ma60.initialized
            or not self._rsi.initialized
            or not self._daily_vol.initialized
            or len(self._closes) < int(self.config.bb_length)
        ):
            return None

        basis = float(self._bb_basis.value)
        stdev = population_stdev(list(self._closes))
        supper = basis + float(self.config.bb_mult_inner) * stdev
        buy_vol, sell_vol = buy_sell_volume(high, low, close, volume)
        daily_avg = float(self._daily_vol.value)
        bull = close > supper and buy_vol > sell_vol and buy_vol > daily_avg

        long_entry = False
        if trade:
            ma3 = float(self._ma3.value)
            ma20 = float(self._ma20.value)
            ma60 = float(self._ma60.value)
            rsi = float(self._rsi.value)
            long_entry = (
                bull
                and close > ma3
                and ma20 > ma60
                and rsi < float(self.config.rsi_max)
            )
        return {"long_entry": long_entry}

    def _should_exit(self, close: float, bar_high: float, avg: float) -> bool:
        min_profit = avg * (1.0 + float(self.config.trail_min_profit_pct))
        if avg * (1.0 + float(self.config.take_profit_pct)) < close:
            return True
        for level in (
            float(self.config.trail_level_1),
            float(self.config.trail_level_2),
            float(self.config.trail_level_3),
        ):
            if bar_high * level < close and close > min_profit:
                return True
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                strategy_size_multiplier=strategy_size_multiplier,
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
        self._ma3.reset()
        self._ma20.reset()
        self._ma60.reset()
        self._rsi.reset()
        self._daily_vol.reset()
        self._weekly_vol.reset()
        self._bb_basis.reset()
        self._closes.clear()
        self._exit_pending = False
