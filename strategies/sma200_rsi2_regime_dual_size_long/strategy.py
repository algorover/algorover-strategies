from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma200-rsi2-regime-dual-size-long"


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self._period = period
        self._up = 0.0
        self._down = 0.0
        self._prev: float | None = None
        self._count = 0
        self.value = 50.0
        self.initialized = False

    def update(self, src: float) -> None:
        if self._prev is None:
            self._prev = src
            return
        change = src - self._prev
        self._prev = src
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self._count += 1
        if self._count <= self._period:
            self._up += gain
            self._down += loss
            if self._count == self._period:
                self._up /= self._period
                self._down /= self._period
                self.initialized = True
                self._set_value()
            return
        self._up = (self._up * (self._period - 1) + gain) / self._period
        self._down = (self._down * (self._period - 1) + loss) / self._period
        self.initialized = True
        self._set_value()

    def _set_value(self) -> None:
        if self._down == 0.0:
            self.value = 100.0
        elif self._up == 0.0:
            self.value = 0.0
        else:
            rs = self._up / self._down
            self.value = 100.0 - 100.0 / (1.0 + rs)

    def reset(self) -> None:
        self._up = 0.0
        self._down = 0.0
        self._prev = None
        self._count = 0
        self.value = 50.0
        self.initialized = False


class Sma200Rsi2RegimeDualSizeLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_length: PositiveInt = 200
    rsi_length: PositiveInt = 2
    rsi_buy: PositiveFloat = 20.0
    rsi_close: PositiveFloat = 80.0
    sma_close_factor: PositiveFloat = 0.95
    trend_position_factor: PositiveFloat = 1.0
    mean_reversion_position_factor: PositiveFloat = 0.5
    enable_mean_reversion: bool = True
    enable_trend_following: bool = True
    warmup_days: PositiveInt = 250
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Sma200Rsi2RegimeDualSizeLong(Strategy):
    """SMA200 regime switch between RSI(2) mean reversion and trend follow.

    FMZ index 5176 — Quantitative-Strategy-Combining-Mean-Reversion-and-Trend-
    Following.md. Long when below SMA200 with RSI(2)<20 (mean reversion) or when
    above SMA200 with close above SMA (trend). Exit via RSI>80 or close below
    SMA200*0.95 depending on entry origin. Dual position sizing factors. Long-only.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL`` (no TF remap).

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    The source dual sizing maps to ``order_fraction x size_factor`` (trend 1.0 / mean
    reversion 0.5, both validated <= 1), one position, no adds. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar low breaches the percentage below the actual average entry (``avg_px_open``),
    then latches (cancel orders, keep closing) until flat with nothing pending. A
    position without a strategy record, or an unexpected short, is closed the same way.
    """

    def __init__(self, config: Sma200Rsi2RegimeDualSizeLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        for name in ("trend_position_factor", "mean_reversion_position_factor"):
            if getattr(config, name) > 1.0:
                raise ValueError(f"{name} must be <= 1 so a single entry stays within order_fraction")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sma = SimpleMovingAverage(int(config.sma_length))
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._trade_origin = ""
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
            self._advance(data.close.as_double(), trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        enter_long, close_long, size_factor = self._advance(bar.close.as_double(), trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(bar.low.as_double(), is_long=is_long)
        if self._exit_pending or stop_hit:
            self._trade_origin = ""
            if self._latch_exit(in_position):
                return
            is_long = False
        if self._has_pending():
            return
        if close_long and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
            self._trade_origin = ""
            return
        if enter_long and not is_long:
            self._trade_origin = "SMA" if size_factor == float(self.config.trend_position_factor) else "RSI"
            self._enter(bar.close.as_double(), size_factor)

    def _advance(self, close: float, *, trade: bool) -> tuple[bool, bool, float]:
        self._sma.update_raw(close)
        self._rsi.update(close)
        enter_long = close_long = False
        size_factor = float(self.config.mean_reversion_position_factor)
        if not trade or not self._sma.initialized or not self._rsi.initialized:
            return enter_long, close_long, size_factor
        sma_val = float(self._sma.value)
        rsi_val = self._rsi.value
        mean_mode = close < sma_val or not self.config.enable_trend_following
        trend_mode = close > sma_val or not self.config.enable_mean_reversion
        rsi_buy = rsi_val < float(self.config.rsi_buy) and self.config.enable_mean_reversion
        rsi_close = rsi_val > float(self.config.rsi_close) and self.config.enable_mean_reversion
        sma_buy = close > sma_val and self.config.enable_trend_following
        sma_close = close < sma_val * float(self.config.sma_close_factor) and self.config.enable_trend_following
        is_buy = (mean_mode and rsi_buy) or (trend_mode and sma_buy)
        enter_long = is_buy
        size_factor = (
            float(self.config.trend_position_factor)
            if sma_buy
            else float(self.config.mean_reversion_position_factor)
        )
        if self._trade_origin == "SMA":
            close_long = sma_close
        elif self._trade_origin == "RSI":
            close_long = rsi_close
        return enter_long, close_long, size_factor

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        if not is_long:
            # Long-only strategy: an unexpected short is closed, never held.
            return True
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        return low * 100.0 <= entry * (100.0 - pct)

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

    def _enter(self, price: float, size_factor: float) -> None:
        quantity = self._qty(price, size_factor)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float, size_factor: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations.

        ``size_factor`` (trend 1.0 / mean reversion 0.5, both <= 1) scales order_fraction.
        """
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction * float(size_factor),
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
            context={"size_factor": float(size_factor), "target_notional": decision.target_notional,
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
        self._trade_origin = ""
        self._rsi.reset()
        self._exit_pending = False
