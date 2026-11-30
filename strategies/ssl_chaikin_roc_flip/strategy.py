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
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def ssl_levels(
    *,
    close: float,
    sma_high: float,
    sma_low: float,
    prev_hlv: int,
) -> tuple[int, float, float]:
    if close > sma_high:
        hlv = 1
    elif close < sma_low:
        hlv = -1
    else:
        hlv = prev_hlv
    if hlv < 0:
        return hlv, sma_low, sma_high
    return hlv, sma_high, sma_low


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


STRATEGY_SLUG = "ssl-chaikin-roc-flip"


class SslChaikinRocFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    chaikin_length: PositiveInt = 15
    upper_threshold: PositiveFloat = 0.04
    lower_threshold: PositiveFloat = 0.02
    ssl_len1: PositiveInt = 9
    ssl_len2: PositiveInt = 10
    roc_length: PositiveInt = 10
    roc_pct_change: PositiveFloat = 4.0
    stop_loss_pct: PositiveFloat = 0.02
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SslChaikinRocFlip(Strategy):
    """SSL channel plus Chaikin MF and ROC momentum flip.

    FMZ index 5298 (Spiral-Breakout-Moving-Average-Strategy.md). Executable Pine:
    long when ``sslUp > sslDown and isMoving()`` or Chaikin MF crosses upper threshold;
    short on mirror condition. Fixed 2% stop from average entry. Source ``period: 45m``
    mapped to ``1-HOUR-LAST-EXTERNAL`` (Binance no 45m); bar lengths rescaled 45/60:
    Chaikin 20→15, SSL 12/13→9/10, ROC 13→10 (ROC % Change threshold stays 4). Date filter omitted.
    Review 2026-08-20: restore ``roc_pct_change=4`` (C2 threshold, not TF-rescaled).

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). A signal against an open position closes it reduce-only first
    and opens the new side only in ``on_position_closed`` once flat with nothing pending
    (the port closed and opened in the same bar). The source 2% stop from the actual average
    entry is kept and checked on every completed bar; a net position without a strategy
    position record (e.g. after a restart) is closed. Stop exits latch (cancel orders,
    reduce-only close) until flat with nothing pending; no entry on that path.
    """

    def __init__(self, config: SslChaikinRocFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be a fraction of at least 0.001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sma_high = SimpleMovingAverage(int(config.ssl_len1))
        self._sma_low = SimpleMovingAverage(int(config.ssl_len2))
        self._roc_ema = ExponentialMovingAverage(max(int(config.roc_length) // 2, 1))
        self._ad_window: deque[float] = deque(maxlen=int(config.chaikin_length))
        self._vol_window: deque[float] = deque(maxlen=int(config.chaikin_length))
        self._roc_history: deque[float] = deque(maxlen=int(config.roc_length) + 1)
        self._hlv = 0
        self._ssl_up = 0.0
        self._ssl_down = 0.0
        self._prev_mf: float | None = None
        self._prev_ssl_up = 0.0
        self._prev_ssl_down = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(close, is_long=is_long)
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals

        if long_sig and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif short_sig and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        prev_ssl_up = self._prev_ssl_up
        prev_ssl_down = self._prev_ssl_down
        prev_mf = self._prev_mf

        if high == low and close == high:
            ad = 0.0
        else:
            ad = ((2.0 * close - low - high) / (high - low)) * volume
        self._ad_window.append(ad)
        self._vol_window.append(volume)

        self._sma_high.update_raw(high)
        self._sma_low.update_raw(low)

        roc_len = int(self.config.roc_length)
        self._roc_history.append(close)
        moving = False
        if len(self._roc_history) > roc_len:
            old = self._roc_history[-1 - roc_len]
            if old != 0.0:
                roc = 100.0 * (close - old) / old
                self._roc_ema.update_raw(roc)
                if self._roc_ema.initialized:
                    emaroc = float(self._roc_ema.value)
                    half = float(self.config.roc_pct_change) / 2.0
                    moving = emaroc > half or emaroc < -half

        mf: float | None = None
        if len(self._ad_window) == int(self.config.chaikin_length):
            vol_sum = sum(self._vol_window)
            mf = sum(self._ad_window) / vol_sum if vol_sum else 0.0

        if not self._sma_high.initialized or not self._sma_low.initialized or mf is None:
            return None

        self._hlv, self._ssl_up, self._ssl_down = ssl_levels(
            close=close,
            sma_high=float(self._sma_high.value),
            sma_low=float(self._sma_low.value),
            prev_hlv=self._hlv or 0,
        )
        long_sig = short_sig = False
        if prev_mf is not None:
            long_sig = (
                self._ssl_up > self._ssl_down and moving
            ) or crossed_over(prev_mf, float(self.config.upper_threshold), mf, float(self.config.upper_threshold))
            short_sig = (
                self._ssl_up < self._ssl_down and moving
            ) or crossed_under(prev_mf, float(self.config.lower_threshold), mf, float(self.config.lower_threshold))

        self._prev_ssl_up = self._ssl_up
        self._prev_ssl_down = self._ssl_down
        self._prev_mf = mf
        if not trade:
            return None
        return long_sig, short_sig

    def _risk_exit_hit(self, close: float, *, is_long: bool) -> bool:
        """Source stop: completed-bar close beyond stop_loss_pct of the actual average entry."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        sl = float(self.config.stop_loss_pct)
        if is_long:
            return close <= entry * (1.0 - sl)
        return close >= entry * (1.0 + sl)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._sma_high.reset()
        self._sma_low.reset()
        self._roc_ema.reset()
        self._ad_window.clear()
        self._vol_window.clear()
        self._roc_history.clear()
        self._hlv = 0
        self._ssl_up = 0.0
        self._ssl_down = 0.0
        self._prev_mf = None
        self._prev_ssl_up = 0.0
        self._prev_ssl_down = 0.0
        self._exit_pending = False
        self._deferred_entry = None
