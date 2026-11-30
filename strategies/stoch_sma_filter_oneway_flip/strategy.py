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
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


STRATEGY_SLUG = "stoch-sma-filter-oneway-flip"


class StochSmaFilterOnewayFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stoch_k_length: PositiveInt = 15
    stoch_k_smooth: PositiveInt = 3
    stoch_d_smooth: PositiveInt = 3
    stoch_buy_level: PositiveFloat = 20.0
    stoch_sell_level: PositiveFloat = 80.0
    sma_high_length: PositiveInt = 50
    sma_low_length: PositiveInt = 50
    sma_filter_enabled: bool = True
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class StochSmaFilterOnewayFlip(Strategy):
    """Stochastic K/D cross with SMA high/low rails and oneway flip entries.

    FMZ index 4309 (X48-DayLight-Hunter-Strategy-Optimization-and-Adaptation.md).
    Pine low-risk thresholds (20/80): long on ``crossover(k,d)`` with ``d <= 20`` and
    price below SMA(low); short on ``crossunder(k,d)`` with ``d >= 80`` and price above
    SMA(high). Default Pine Trend/martingale/PNL exits omitted; oneway flip on signal.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Changelog 2026-09-26: Strategy Refactor V3. Opening orders use the shared managed
    capital fraction (``initial_capital x leverage x order_fraction``, replacing the
    account-balance ``notional_fraction``) with the Runtime exposure snapshot. A flip
    closes reduce-only first and opens only in ``on_position_closed`` once flat with
    nothing pending. Added ``stop_loss_pct`` loss exit from the actual average fill on
    completed bars; it (or a position without an average entry, e.g. after a restart)
    cancels open orders and latches reduce-only closes until flat.
    """

    def __init__(self, config: StochSmaFilterOnewayFlipConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        k_len = int(config.stoch_k_length)
        self._highs: deque[float] = deque(maxlen=k_len + 2)
        self._lows: deque[float] = deque(maxlen=k_len + 2)
        self._closes: deque[float] = deque(maxlen=k_len + 2)
        self._raw_k: deque[float] = deque(maxlen=int(config.stoch_k_smooth) + 2)
        self._d_window: deque[float] = deque(maxlen=int(config.stoch_d_smooth))
        self._sma_high = SimpleMovingAverage(int(config.sma_high_length))
        self._sma_low = SimpleMovingAverage(int(config.sma_low_length))
        self._prev_k = 0.0
        self._prev_d = 0.0
        self._k_ready = False
        self._d_ready = False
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
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        close = bar.close.as_double()
        side = OrderSide.BUY if long_sig else OrderSide.SELL if short_sig else None
        if side is None:
            return
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average fill, scaled by 100 to avoid float misses."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        self._sma_high.update_raw(high)
        self._sma_low.update_raw(low)

        k_len = int(self.config.stoch_k_length)
        if len(self._highs) < k_len:
            return None
        hh = max(list(self._highs)[-k_len:])
        ll = min(list(self._lows)[-k_len:])
        denom = hh - ll
        raw = 0.0 if denom == 0.0 else 100.0 * (close - ll) / denom
        self._raw_k.append(raw)
        if len(self._raw_k) < int(self.config.stoch_k_smooth):
            return None
        k = sum(self._raw_k) / len(self._raw_k)
        self._d_window.append(k)
        if len(self._d_window) < int(self.config.stoch_d_smooth):
            return None
        d = sum(self._d_window) / len(self._d_window)

        if not self._k_ready:
            self._prev_k, self._prev_d = k, d
            self._k_ready = True
            return None
        if not self._d_ready:
            self._prev_k, self._prev_d = k, d
            self._d_ready = True
            return None

        cross_up = _crossed_over(self._prev_k, self._prev_d, k, d)
        cross_down = _crossed_under(self._prev_k, self._prev_d, k, d)
        self._prev_k, self._prev_d = k, d

        if not trade or not self._sma_high.initialized or not self._sma_low.initialized:
            return None

        buy_level = float(self.config.stoch_buy_level)
        sell_level = float(self.config.stoch_sell_level)
        high_line = float(self._sma_high.value)
        low_line = float(self._sma_low.value)
        if self.config.sma_filter_enabled:
            long_sig = cross_up and d <= buy_level and close < low_line and open_ < low_line
            short_sig = cross_down and d >= sell_level and close > high_line and open_ > high_line
        else:
            long_sig = cross_up and d <= buy_level
            short_sig = cross_down and d >= sell_level
        return long_sig, short_sig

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
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        k_len = int(self.config.stoch_k_length)
        self._highs = deque(maxlen=k_len + 2)
        self._lows = deque(maxlen=k_len + 2)
        self._closes = deque(maxlen=k_len + 2)
        self._raw_k = deque(maxlen=int(self.config.stoch_k_smooth) + 2)
        self._d_window = deque(maxlen=int(self.config.stoch_d_smooth))
        self._sma_high.reset()
        self._sma_low.reset()
        self._prev_k = 0.0
        self._prev_d = 0.0
        self._k_ready = False
        self._d_ready = False
