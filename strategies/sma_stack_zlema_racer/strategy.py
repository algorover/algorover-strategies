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


class _ZeroLagEma:
    def __init__(self, length: int) -> None:
        self._ema1 = ExponentialMovingAverage(length)
        self._ema2 = ExponentialMovingAverage(length)

    def update(self, price: float) -> float | None:
        self._ema1.update_raw(price)
        if not self._ema1.initialized:
            return None
        self._ema2.update_raw(self._ema1.value)
        if not self._ema2.initialized:
            return None
        return self._ema1.value + (self._ema1.value - self._ema2.value)

    def reset(self) -> None:
        self._ema1.reset()
        self._ema2.reset()


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _rising(history: deque[float], span: int) -> bool:
    if len(history) <= span:
        return False
    return history[-1] > history[-1 - span]


def _falling(history: deque[float], span: int) -> bool:
    if len(history) <= span:
        return False
    return history[-1] < history[-1 - span]


STRATEGY_SLUG = "sma-stack-zlema-racer"


class SmaStackZlemaRacerConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma1_length: PositiveInt = 10
    sma2_length: PositiveInt = 20
    sma3_length: PositiveInt = 50
    sma4_length: PositiveInt = 100
    sma5_length: PositiveInt = 200
    sma_dir_span: PositiveInt = 4
    zlema_fast_length: PositiveInt = 9
    zlema_slow_length: PositiveInt = 21
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SmaStackZlemaRacer(Strategy):
    """Stacked SMA trend entries with ZLEMA and SMA cross exits.

    FMZ index 3258 — 基于多周期SMA指标的趋势跟踪策略Trend-Following-Strategy-Based-on-Multi-Period-SMA.md.
    Pine optional trailing stop and start-time limiter are off by default and omitted.
    Source chart period 2h. Changelog 2026-08-14: same-bar order matches Pine
    (strategy.entry before strategy.close).

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the preset
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    The source exits are ZLEMA/SMA crosses only, so V3 adds ``stop_loss_pct`` from the
    actual average fill on completed bars; a hit latches (cancel orders, keep closing
    reduce-only) until flat with nothing pending. An entry against an open position
    closes reduce-only first and opens the new side only in ``on_position_closed`` once
    flat with nothing pending (the source entry-before-close order keeps the new side).
    """

    def __init__(self, config: SmaStackZlemaRacerConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be between 0.1 and 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_bar_type = config.bar_type
        self._sma10 = SimpleMovingAverage(config.sma1_length)
        self._sma20 = SimpleMovingAverage(config.sma2_length)
        self._sma50 = SimpleMovingAverage(config.sma3_length)
        self._sma100 = SimpleMovingAverage(config.sma4_length)
        self._sma200 = SimpleMovingAverage(config.sma5_length)
        self._zlema_fast = _ZeroLagEma(config.zlema_fast_length)
        self._zlema_slow = _ZeroLagEma(config.zlema_slow_length)
        self._hist10: deque[float] = deque(maxlen=config.sma_dir_span + 2)
        self._hist20: deque[float] = deque(maxlen=config.sma_dir_span + 2)
        self._hist50: deque[float] = deque(maxlen=config.sma_dir_span + 2)
        self._hist100: deque[float] = deque(maxlen=config.sma_dir_span + 2)
        self._hist200: deque[float] = deque(maxlen=config.sma_dir_span + 2)
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._prev_sma10: float | None = None
        self._prev_sma20: float | None = None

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
            self._update(data)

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
        prior = self._snapshot_prev()
        state = self._update(bar)
        if prior is None or state is None:
            return None
        long_exit = _crossed_under(
            prior["fast"], prior["slow"], state["fast"], state["slow"],
        ) or _crossed_under(
            prior["sma10"], prior["sma20"], state["sma10"], state["sma20"],
        )
        short_exit = _crossed_over(
            prior["fast"], prior["slow"], state["fast"], state["slow"],
        ) or _crossed_over(
            prior["sma10"], prior["sma20"], state["sma10"], state["sma20"],
        )
        return {"long": bool(state["long_cond"]), "short": bool(state["short_cond"]),
                "exit_long": long_exit, "exit_short": short_exit}

    def _snapshot_prev(self) -> dict[str, float] | None:
        if (
            self._prev_fast is None
            or self._prev_slow is None
            or self._prev_sma10 is None
            or self._prev_sma20 is None
        ):
            return None
        return {
            "fast": self._prev_fast,
            "slow": self._prev_slow,
            "sma10": self._prev_sma10,
            "sma20": self._prev_sma20,
        }

    def _update(self, bar: Bar) -> dict[str, float | bool] | None:
        close = bar.close.as_double()
        for sma, hist in (
            (self._sma10, self._hist10),
            (self._sma20, self._hist20),
            (self._sma50, self._hist50),
            (self._sma100, self._hist100),
            (self._sma200, self._hist200),
        ):
            sma.update_raw(close)
            if not sma.initialized:
                return None
            hist.append(sma.value)

        fast = self._zlema_fast.update(close)
        slow = self._zlema_slow.update(close)
        if fast is None or slow is None:
            return None
        if len(self._hist10) <= self.config.sma_dir_span:
            return None

        span = self.config.sma_dir_span
        dir_up = (
            _rising(self._hist10, span)
            and _rising(self._hist20, span)
            and _rising(self._hist100, span)
            and _rising(self._hist200, span)
        )
        dir_dn = (
            _falling(self._hist10, span)
            and _falling(self._hist20, span)
            and _falling(self._hist100, span)
            and _falling(self._hist200, span)
        )
        sma10 = self._sma10.value
        sma20 = self._sma20.value
        sma50 = self._sma50.value
        sma100 = self._sma100.value
        long_cond = (
            sma10 > sma20
            and sma20 > sma50
            and sma50 > sma100
            and dir_up
        )
        short_cond = sma10 < sma20 and sma20 < sma50 and dir_dn

        snapshot = {
            "fast": fast,
            "slow": slow,
            "sma10": sma10,
            "sma20": sma20,
            "long_cond": long_cond,
            "short_cond": short_cond,
        }
        self._prev_fast = fast
        self._prev_slow = slow
        self._prev_sma10 = sma10
        self._prev_sma20 = sma20
        return snapshot

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """V3 percent loss exit from the actual average fill (restart-safe)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        sl = float(self.config.stop_loss_pct)
        high = bar.high.as_double() * 100.0
        low = bar.low.as_double() * 100.0
        if is_long:
            return low <= entry * (100.0 - sl)
        return high >= entry * (100.0 + sl)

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

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._quantity(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def _quantity(self, price: float):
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
        for sma in (
            self._sma10,
            self._sma20,
            self._sma50,
            self._sma100,
            self._sma200,
        ):
            sma.reset()
        self._zlema_fast.reset()
        self._zlema_slow.reset()
        for hist in (
            self._hist10,
            self._hist20,
            self._hist50,
            self._hist100,
            self._hist200,
        ):
            hist.clear()
        self._prev_fast = None
        self._prev_slow = None
        self._prev_sma10 = None
        self._prev_sma20 = None
        self._exit_pending = False
        self._deferred_entry = None
