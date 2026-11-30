from __future__ import annotations

from collections import deque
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
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "multi-ema-rsi-trend-long"


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _RsiOnSma:
    """Pine ``ta.rsi(ta.sma(close, n), n)``."""

    def __init__(self, sma_period: int, rsi_period: int) -> None:
        self._sma_values: deque[float] = deque(maxlen=sma_period)
        self._rsi = RelativeStrengthIndex(rsi_period, ma_type=MovingAverageType.WILDER)
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        self._sma_values.append(close)
        if len(self._sma_values) < self._sma_values.maxlen:
            return None
        sma = sum(self._sma_values) / len(self._sma_values)
        self._rsi.update_raw(sma)
        if self._rsi.initialized:
            self.value = float(self._rsi.value)
        return self.value

    @property
    def initialized(self) -> bool:
        return self.value is not None


class MultiEmaRsiTrendLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast: PositiveInt = 27
    ema_mid: PositiveInt = 63
    ema_slow: PositiveInt = 153
    rsi_sma_period: PositiveInt = 42
    rsi_period: PositiveInt = 42
    rsi_entry_arm: PositiveFloat = 65.0
    rsi_entry_confirm: PositiveFloat = 60.0
    rsi_exit: PositiveFloat = 40.0
    take_profit_pct: PositiveFloat = 25.0
    stop_loss_pct: PositiveFloat = 2.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MultiEmaRsiTrendLong(Strategy):
    """Multi-EMA cross long entries with RSI-on-SMA filter and percent exits.

    FMZ index 3289 (Multi-EMA-and-RSI-Trend-Following-Strategy.md).
    Long when (9/21 or 21/51 EMA cross) with RSI>65, entry when RSI>60.
    Exit on 9/51 crossunder, +25% TP, RSI<40, or -2% SL. Long-only.
    Source ``period: 3h`` → ``1-HOUR-LAST-EXTERNAL`` (Binance no 3h); EMA/RSI
    lengths rescaled ×3 for equivalent lookback. Managed ``order_fraction`` sizing
    replaces Pine unit qty.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). The source percent stop
    (``stop_loss_pct`` from the actual average fill ``avg_px_open``, checked on completed
    bar closes) now cancels open orders and closes reduce-only, latching until flat with
    nothing pending. A long without a strategy position record, or an unexpected short,
    is closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and latched exits.
    """

    def __init__(self, config: MultiEmaRsiTrendLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self.signal_bar_type = config.bar_type
        self._ema0: float | None = None
        self._ema1: float | None = None
        self._ema2: float | None = None
        self._prev_ema0 = self._prev_ema1 = self._prev_ema2 = 0.0
        self._rsi = _RsiOnSma(int(config.rsi_sma_period), int(config.rsi_period))
        self._ready = False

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
        self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> None:
        close = bar.close.as_double()
        prev0, prev1, prev2 = self._prev_ema0, self._prev_ema1, self._prev_ema2
        self._ema0 = ema_next(self._ema0, close, int(self.config.ema_fast))
        self._ema1 = ema_next(self._ema1, close, int(self.config.ema_mid))
        self._ema2 = ema_next(self._ema2, close, int(self.config.ema_slow))
        rsi_val = self._rsi.update(close)
        if (
            self._ema0 is None
            or self._ema1 is None
            or self._ema2 is None
            or rsi_val is None
        ):
            if self._ema0 is not None and self._ema1 is not None and self._ema2 is not None:
                self._prev_ema0, self._prev_ema1, self._prev_ema2 = (
                    self._ema0,
                    self._ema1,
                    self._ema2,
                )
            return
        self._ready = True
        long_entry_arm = (
            crossed_over(prev0, prev1, self._ema0, self._ema1)
            or crossed_over(prev1, prev2, self._ema1, self._ema2)
        ) and rsi_val > float(self.config.rsi_entry_arm)
        long_entry = long_entry_arm and rsi_val > float(self.config.rsi_entry_confirm)
        long_exit = crossed_under(prev0, prev2, self._ema0, self._ema2) or rsi_val < float(
            self.config.rsi_exit
        )
        self._prev_ema0, self._prev_ema1, self._prev_ema2 = self._ema0, self._ema1, self._ema2
        if not trade or not self._ready:
            return
        self._trade(close, long_entry=long_entry, long_exit=long_exit)

    def _trade(self, close: float, *, long_entry: bool, long_exit: bool) -> None:
        if self._has_pending():
            return
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        avg = self._strategy_entry() if is_long else None
        # Long-only: an unexpected short, or a long without a strategy position record
        # (restart), is closed rather than held; the source percent stop is latched too.
        risk_exit = is_short or (is_long and (
            avg is None or close * 100.0 <= avg * (100.0 - float(self.config.stop_loss_pct))
        ))
        if self._exit_pending or risk_exit:
            if self._latch_exit(in_position):
                return
            is_long = False
        if is_long and avg is not None and (
            long_exit or close >= avg * (1.0 + float(self.config.take_profit_pct) / 100.0)
        ):
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if long_entry and not is_long:
            self._enter(OrderSide.BUY, close)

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

    def _strategy_entry(self) -> float | None:
        """Actual average fill of the strategy position record, or None when missing."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema0 = self._ema1 = self._ema2 = None
        self._prev_ema0 = self._prev_ema1 = self._prev_ema2 = 0.0
        self._ready = False
        self._exit_pending = False
