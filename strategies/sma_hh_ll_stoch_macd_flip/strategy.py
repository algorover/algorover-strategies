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


STRATEGY_SLUG = "sma-hh-ll-stoch-macd-flip"


def _stochastic_raw(close: float, highs: tuple[float, ...], lows: tuple[float, ...]) -> float | None:
    highest = max(highs)
    lowest = min(lows)
    if highest == lowest:
        return None
    return 100.0 * (close - lowest) / (highest - lowest)


class SmaHhLlStochMacdFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    long_mode: bool = True
    use_macd_filter: bool = True
    use_signal_filter: bool = True
    sma_period: PositiveInt = 20
    stoch_period: PositiveInt = 5
    macd_fast: PositiveInt = 5
    macd_slow: PositiveInt = 20
    macd_signal: PositiveInt = 30
    stoch_smooth_k: PositiveInt = 2
    stoch_smooth_d: PositiveInt = 3
    warmup_days: PositiveInt = 90
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SmaHhLlStochMacdFlip(Strategy):
    """SMA trend HH/LL breakout with centered stoch exit flip.

    FMZ index 5434 (趋势追踪买卖策略Trend-Following-Buy-and-Sell-Strategy.md).
    ``long_mode=true``: long on higher-high breakout in rising SMA with optional
    MACD/signal filters; flip short when centered %K falls. ``long_mode=false``:
    short on lower-low breakdown in falling SMA; flip long when %K rises. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. Pine month/year calendar gate omitted.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). A
    reversal closes reduce-only first and opens the new side only in
    ``on_position_closed`` once the account is flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry, then latches until flat
    with nothing pending.
    """

    def __init__(self, config: SmaHhLlStochMacdFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        hist = max(int(config.sma_period), int(config.stoch_period), int(config.macd_slow), 3)
        self._highs: deque[float] = deque(maxlen=hist)
        self._lows: deque[float] = deque(maxlen=hist)
        self._raw_stoch: deque[float] = deque(maxlen=int(config.stoch_smooth_k))
        self._k_centered: deque[float] = deque(maxlen=2)
        self._sma = SimpleMovingAverage(int(config.sma_period))
        self._prev_sma: float | None = None
        self._ema_fast = ExponentialMovingAverage(int(config.macd_fast))
        self._ema_slow = ExponentialMovingAverage(int(config.macd_slow))
        self._ema_signal = ExponentialMovingAverage(int(config.macd_signal))
        self._prev_macd: float | None = None
        self._prev_signal: float | None = None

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
        signals = self._signals(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None:
            return
        exiting = (is_long and signals["exit_long"]) or (is_short and signals["exit_short"])
        side = None
        if signals["long"] and not is_long:
            side = OrderSide.BUY
        elif signals["short"] and not is_short:
            side = OrderSide.SELL
        if exiting or (side is not None and in_position):
            # Close reduce-only first; a new side opens only once actually flat.
            if side is not None and not self._has_pending():
                self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        if side is None or self._has_pending():
            return
        self._enter(side, close)

    def _signals(self, bar: Bar) -> dict[str, bool] | None:
        signals = self._advance(bar, trade=True)
        if signals is None:
            return None
        return {"long": signals["enter_long"] or signals["flip_long"],
                "short": signals["enter_short"] or signals["flip_short"],
                "exit_long": False, "exit_short": False}

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._sma.update_raw(close)
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)

        if len(self._highs) < 3 or not self._sma.initialized:
            return None
        if not (self._ema_fast.initialized and self._ema_slow.initialized):
            return None

        macd = float(self._ema_fast.value) - float(self._ema_slow.value)
        self._ema_signal.update_raw(macd)
        if not self._ema_signal.initialized:
            return None

        stoch_period = int(self.config.stoch_period)
        if len(self._highs) >= stoch_period:
            raw = _stochastic_raw(
                close,
                tuple(list(self._highs)[-stoch_period:]),
                tuple(list(self._lows)[-stoch_period:]),
            )
            if raw is not None:
                self._raw_stoch.append(raw)
            if self._raw_stoch:
                k = sum(self._raw_stoch) / len(self._raw_stoch) - 50.0
                self._k_centered.append(k)

        sma_val = float(self._sma.value)
        prev_sma = self._prev_sma
        signal_line = float(self._ema_signal.value)
        prev_macd = self._prev_macd
        prev_signal = self._prev_signal
        self._prev_sma = sma_val
        self._prev_macd = macd
        self._prev_signal = signal_line

        if not trade or prev_sma is None or prev_macd is None or prev_signal is None:
            return None
        if len(self._k_centered) < 2 or len(self._highs) < 3:
            return None

        h0, h1, h2 = self._highs[-1], self._highs[-2], self._highs[-3]
        l0, l1, l2 = self._lows[-1], self._lows[-2], self._lows[-3]
        k_now, k_prev = self._k_centered[-1], self._k_centered[-2]
        macd_ok_long = (not self.config.use_macd_filter) or macd > prev_macd
        signal_ok_long = (not self.config.use_signal_filter) or signal_line > prev_signal
        macd_ok_short = (not self.config.use_macd_filter) or macd < prev_macd
        signal_ok_short = (not self.config.use_signal_filter) or signal_line < prev_signal

        enter_long = False
        enter_short = False
        flip_short = False
        flip_long = False
        if self.config.long_mode:
            enter_long = (
                h2 >= h1
                and h0 > h1
                and sma_val > prev_sma
                and macd_ok_long
                and signal_ok_long
            )
            flip_short = k_now < k_prev
        else:
            enter_short = (
                l2 <= l1
                and l0 < l1
                and sma_val < prev_sma
                and macd_ok_short
                and signal_ok_short
            )
            flip_long = k_now > k_prev

        is_flat = not (
            self.portfolio.is_net_long(self.config.instrument_id)
            or self.portfolio.is_net_short(self.config.instrument_id)
        )
        return {
            "enter_long": enter_long and is_flat,
            "enter_short": enter_short and is_flat,
            "flip_short": flip_short and not is_flat,
            "flip_long": flip_long and not is_flat,
        }

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= entry * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= entry * (100.0 + pct)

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._raw_stoch.clear()
        self._k_centered.clear()
        self._sma.reset()
        self._ema_fast.reset()
        self._ema_slow.reset()
        self._ema_signal.reset()
        self._prev_sma = None
        self._prev_macd = None
        self._prev_signal = None
        self._exit_pending = False
        self._deferred_entry = None
