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


STRATEGY_SLUG = "rsi-macd-36high-breakout-long"


def _sma_rsi(closes: deque[float], period: int) -> float | None:
    if len(closes) < period + 1:
        return None
    gains: list[float] = []
    losses: list[float] = []
    values = list(closes)
    for idx in range(len(values) - period, len(values)):
        delta = values[idx] - values[idx - 1]
        gains.append(delta if delta > 0 else 0.0)
        losses.append(-delta if delta < 0 else 0.0)
    avg_gain = sum(gains) / period
    avg_loss = sum(losses) / period
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def _rolling_max(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    return max(window)


class RsiMacd36HighBreakoutLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 14
    highest_lookback: PositiveInt = 36
    hold_bars: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RsiMacd36HighBreakoutLong(Strategy):
    """RSI and MACD rolling-high breakout long with timed exit.

    FMZ index 4748 (Monthly-Parabolic-Breakout-Strategy.md). Long when 14-period
    SMA-RSI and either MACD spread (EMA4-EMA9 or EMA12-EMA26) simultaneously
    reach their ``highest(..., 36)`` window highs; exit after 30 daily bars.
    Pine title says months but executable lookback is 36 bars on the chart period.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Changelog 2026-08-20: initial port; Pine v4 SMA RSI retained.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot. The source has no loss
    exit, so V3 adds ``stop_loss_pct`` from the actual average entry price (restart safe);
    a breach, or a position without a strategy record, cancels open orders and latches
    reduce-only closes until actually flat with nothing pending.
    """

    def __init__(self, config: RsiMacd36HighBreakoutLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.leverage < 1.0:
            raise ValueError("leverage must be at least 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        history = max(int(config.highest_lookback), int(config.rsi_period) + 2) + 5
        self._closes: deque[float] = deque(maxlen=history)
        self._rsi_history: deque[float] = deque(maxlen=int(config.highest_lookback))
        self._macd1_history: deque[float] = deque(maxlen=int(config.highest_lookback))
        self._macd2_history: deque[float] = deque(maxlen=int(config.highest_lookback))
        self._ema4 = ExponentialMovingAverage(4)
        self._ema9 = ExponentialMovingAverage(9)
        self._ema12 = ExponentialMovingAverage(12)
        self._ema26 = ExponentialMovingAverage(26)
        self._bars_in_trade = 0
        self._exit_pending = False
        self._deferred_entry = None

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
        buy_signal = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        exit_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            self._bars_in_trade = 0
            is_long = in_position = False
        if buy_signal is None or self._has_pending():
            return
        close = bar.close.as_double()

        if in_position:
            self._bars_in_trade += 1
            if self._bars_in_trade >= int(self.config.hold_bars):
                self.close_all_positions(trade_id, reduce_only=True)
                self._bars_in_trade = 0
            return

        if buy_signal:
            self._enter(OrderSide.BUY, close)
            self._bars_in_trade = 0

    def _advance(self, bar: Bar, *, trade: bool) -> bool | None:
        close = bar.close.as_double()
        self._closes.append(close)
        self._ema4.update_raw(close)
        self._ema9.update_raw(close)
        self._ema12.update_raw(close)
        self._ema26.update_raw(close)

        rsi = _sma_rsi(self._closes, int(self.config.rsi_period))
        if rsi is None or not all(
            x.initialized for x in (self._ema4, self._ema9, self._ema12, self._ema26)
        ):
            return None

        macd1 = float(self._ema4.value) - float(self._ema9.value)
        macd2 = float(self._ema12.value) - float(self._ema26.value)
        self._rsi_history.append(rsi)
        self._macd1_history.append(macd1)
        self._macd2_history.append(macd2)

        highest_rsi = _rolling_max(self._rsi_history, int(self.config.highest_lookback))
        highest_macd1 = _rolling_max(self._macd1_history, int(self.config.highest_lookback))
        highest_macd2 = _rolling_max(self._macd2_history, int(self.config.highest_lookback))
        if highest_rsi is None or highest_macd1 is None or highest_macd2 is None:
            return None

        buy_signal = rsi >= highest_rsi and (
            macd1 >= highest_macd1 or macd2 >= highest_macd2
        )
        if not trade:
            return None
        return buy_signal

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Loss exit: ``stop_loss_pct`` from the actual average entry price (restart safe)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self._closes.clear()
        self._rsi_history.clear()
        self._macd1_history.clear()
        self._macd2_history.clear()
        self._ema4.reset()
        self._ema9.reset()
        self._ema12.reset()
        self._ema26.reset()
        self._bars_in_trade = 0
        self._exit_pending = False
