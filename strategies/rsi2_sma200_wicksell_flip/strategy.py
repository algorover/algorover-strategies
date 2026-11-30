from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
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


STRATEGY_SLUG = "rsi2-sma200-wicksell-flip"


class Rsi2Sma200WicksellFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 2
    rsi_long_entry_max: PositiveFloat = 20.0
    rsi_short_entry_min: PositiveFloat = 80.0
    rsi_long_exit_min: PositiveFloat = 80.0
    rsi_short_exit_max: PositiveFloat = 10.0
    sma_trend_length: PositiveInt = 200
    ema_short_length: PositiveInt = 20
    ema_short_exit_length: PositiveInt = 20
    ema_long_exit_length: PositiveInt = 80
    stop_loss_offset: PositiveFloat = 50.0
    trail_offset: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class Rsi2Sma200WicksellFlip(Strategy):
    """RSI(2) extremes with SMA200 trend filter and EMA exits.

    FMZ index 4040 (Multiple-Timeframe-Filtered-Trend-Following-Strategy.md). Executable
    Pine from ``Nostradamus by Wicksell 2.0``: long when ``rsi(2) <= 20`` and
    ``close >= sma(200)``; close long when ``rsi(2) >= 80``; short when ``rsi(2) >= 80``
    and ``close <= sma(200)``; close short when ``low <= ema(20)`` and ``rsi(2) <= 10``.
    Pine stop ``5000`` and trail ``1000`` map to 50 / 10 USDT absolute offsets; take-profit
    disabled (Pine default 100000000). Source ``period: 1h`` on ``1-HOUR-LAST-EXTERNAL``.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and exposure gate; a reversal
    closes reduce-only first and opens only once flat; stop exits latch until flat; after a
    restart the stop is rebuilt from the actual average entry, or the position is closed.
    """

    def __init__(self, config: Rsi2Sma200WicksellFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_equivalent_leverage is None or config.max_equivalent_leverage <= 0.0:
            raise ValueError("max_equivalent_leverage must be positive")
        if config.stop_loss_offset < 0.01 or config.trail_offset < 0.01:
            raise ValueError("stop_loss_offset and trail_offset must be at least 0.01")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._sma200 = SimpleMovingAverage(int(config.sma_trend_length))
        self._ema_short = ExponentialMovingAverage(int(config.ema_short_length))
        self._ema_short_exit = ExponentialMovingAverage(int(config.ema_short_exit_length))
        self._ema_long_exit = ExponentialMovingAverage(int(config.ema_long_exit_length))
        self._stop_price = 0.0
        self._trail_anchor = 0.0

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
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        signals = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if self._exit_pending and self._latch_exit(is_long or is_short):
            return
        if is_long or is_short:
            if self._stop_price <= 0.0 and not self._rearm_from_position(long=is_long):
                # Net position without a strategy position record: exit rather than hold unprotected.
                self._latch_exit(True)
                return
            self._update_trail(long=is_long, high=high, low=low)
            if self._risk_hit(long=is_long, high=high, low=low):
                self._clear_risk()
                self._latch_exit(True)
                return

        if signals is None or self._has_pending():
            return

        if is_long and signals["exit_long"]:
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_risk()
            return
        if is_short and signals["exit_short"]:
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_risk()
            return

        if signals["long"] and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
                return
            self._enter(OrderSide.BUY, close)
            self._arm_risk(long=True, price=close)
        elif signals["short"] and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
                return
            self._enter(OrderSide.SELL, close)
            self._arm_risk(long=False, price=close)

    def _rearm_from_position(self, *, long: bool) -> bool:
        """Rebuild the stop from the actual average entry after a restart."""
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        self._arm_risk(long=long, price=entry)
        return True

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self._clear_risk()
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)
        self._arm_risk(long=side == OrderSide.BUY, price=price)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        low = bar.low.as_double()
        self._rsi.update_raw(close)
        self._sma200.update_raw(close)
        self._ema_short.update_raw(close)
        self._ema_short_exit.update_raw(close)
        self._ema_long_exit.update_raw(close)
        if not all(
            (
                self._rsi.initialized,
                self._sma200.initialized,
                self._ema_short.initialized,
                self._ema_short_exit.initialized,
                self._ema_long_exit.initialized,
            )
        ):
            return None
        rsi_val = float(self._rsi.value)
        sma200 = float(self._sma200.value)
        ema_short = float(self._ema_short_exit.value)
        if not trade:
            return None
        return {
            "long": rsi_val <= float(self.config.rsi_long_entry_max) and close >= sma200,
            "short": rsi_val >= float(self.config.rsi_short_entry_min) and close <= sma200,
            "exit_long": rsi_val >= float(self.config.rsi_long_exit_min),
            "exit_short": low <= ema_short and rsi_val <= float(self.config.rsi_short_exit_max),
        }

    def _arm_risk(self, *, long: bool, price: float) -> None:
        offset = float(self.config.stop_loss_offset)
        self._trail_anchor = price
        self._stop_price = price - offset if long else price + offset

    def _update_trail(self, *, long: bool, high: float, low: float) -> None:
        trail = float(self.config.trail_offset)
        if long:
            self._trail_anchor = max(self._trail_anchor, high)
            self._stop_price = max(self._stop_price, self._trail_anchor - trail)
        else:
            self._trail_anchor = min(self._trail_anchor or low, low)
            self._stop_price = min(self._stop_price, self._trail_anchor + trail)

    def _risk_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0:
            return False
        return low <= self._stop_price if long else high >= self._stop_price

    def _clear_risk(self) -> None:
        self._stop_price = 0.0
        self._trail_anchor = 0.0

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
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

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._clear_risk()
