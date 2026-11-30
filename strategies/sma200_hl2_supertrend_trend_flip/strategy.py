from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma200-hl2-supertrend-trend-flip"


class _Hl2Supertrend:
    """Pine trendUp/trendDown SuperTrend from FMZ 5614."""

    def __init__(self, factor: float) -> None:
        self.factor = factor
        self.trend_up: float | None = None
        self.trend_down: float | None = None
        self.trend = 1
        self.prev_close: float | None = None

    def update(self, high: float, low: float, close: float, atr: float) -> int:
        hl = (high + low) / 2.0
        up = hl - self.factor * atr
        dn = hl + self.factor * atr
        prior_up = self.trend_up if self.trend_up is not None else up
        prior_dn = self.trend_down if self.trend_down is not None else dn
        prior_trend = self.trend
        prev_close = self.prev_close if self.prev_close is not None else close
        self.trend_up = max(up, prior_up) if prev_close > prior_up else up
        self.trend_down = min(dn, prior_dn) if prev_close < prior_dn else dn
        if close > prior_dn:
            self.trend = 1
        elif close < prior_up:
            self.trend = -1
        else:
            self.trend = prior_trend
        self.prev_close = close
        return self.trend

    def reset(self) -> None:
        self.trend_up = self.trend_down = self.prev_close = None
        self.trend = 1


class Sma200Hl2SupertrendTrendFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    supertrend_period: PositiveInt = 42
    supertrend_factor: PositiveFloat = 3.0
    sma_length: PositiveInt = 600
    warmup_days: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class Sma200Hl2SupertrendTrendFlip(Strategy):
    """SMA200 filter with HL2 SuperTrend entries and trend-flip exits.

    FMZ index 5614 (Long-term-Trend-and-Volatility-Recognition-Combined-Exponential-
    Moving-Average-SuperTrend-Quantitative-Trading-Strategy.md). Long when close is
    above SMA and ``trend == 1``; short when below SMA and ``trend == -1``; close
    long/short on SuperTrend reversal only. Source ``period: 3h`` maps to
    ``1-HOUR-LAST-EXTERNAL`` (Binance has no 3h); SMA 200 and ATR 14 rescaled to
    600 and 42 bars to preserve lookback.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    A SuperTrend reversal against an open position closes it reduce-only first; an
    opposite entry on the same bar opens only in ``on_position_closed`` once the account
    is flat with no pending orders. The added ``stop_loss_pct`` loss exit (not in the
    source) closes reduce-only when a completed bar breaches the percentage from the
    actual average entry, then latches (cancel orders, keep closing) until flat with
    nothing pending; a position without a strategy record is closed the same way.
    """

    def __init__(self, config: Sma200Hl2SupertrendTrendFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._atr = AverageTrueRange(
            int(config.supertrend_period),
            ma_type=MovingAverageType.WILDER,
        )
        self._sma = SimpleMovingAverage(int(config.sma_length))
        self._supertrend = _Hl2Supertrend(float(config.supertrend_factor))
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
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        state = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if state is None or self._has_pending():
            return

        trend, close, sma = state
        close_needed = False
        if is_long and trend == -1:
            close_needed = True
            is_long = False
        elif is_short and trend == 1:
            close_needed = True
            is_short = False

        long_entry = close > sma and trend == 1
        short_entry = close < sma and trend == -1
        side = None
        if long_entry and not is_long:
            side = OrderSide.BUY
        elif short_entry and not is_short:
            side = OrderSide.SELL
        if side is not None and (is_long or is_short):
            close_needed = True

        if close_needed:
            # Close first; any new side opens only once actually flat.
            if side is not None:
                self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if side is not None:
            self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[int, float, float] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._atr.update_raw(high, low, close)
        self._sma.update_raw(close)
        if not self._atr.initialized or not self._sma.initialized:
            return None
        trend = self._supertrend.update(high, low, close, float(self._atr.value))
        if not trade:
            return None
        return trend, close, float(self._sma.value)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            )
        )

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._atr.reset()
        self._sma.reset()
        self._supertrend.reset()
        self._exit_pending = False
        self._deferred_entry = None
