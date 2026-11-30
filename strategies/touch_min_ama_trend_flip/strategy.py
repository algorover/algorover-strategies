from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

STRATEGY_SLUG = "touch-min-ama-trend-flip"


class _ScmaTracker:
    def __init__(self, smoothing: int) -> None:
        self.smoothing = smoothing
        self._ema: float | None = None

    def update(self, cma: float) -> tuple[float, float | None]:
        if self._ema is None:
            self._ema = cma
            return cma, None
        alpha = 2.0 / (self.smoothing + 1.0)
        prev = self._ema
        self._ema = alpha * cma + (1.0 - alpha) * prev
        return self._ema, prev


class TouchMinAmaTrendFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    start_period: PositiveInt = 20
    lookback: PositiveInt = 20
    smoothing: PositiveInt = 3
    warmup_days: PositiveInt = 220
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class TouchMinAmaTrendFlip(Strategy):
    """Touch-minimized adaptive MA trend flip.

    FMZ index 5256 (Adaptive-Moving-Average-Quantitative-Strategy.md). Executable Pine
    adjusts MA length by wick/body touches, smooths with EMA(3), and enters long/short
    on ``change_to_uptrend`` / ``change_to_downtrend``. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. ``in_date_range`` omitted (framework backtest window).

    2026-08-20: Review vs Pine — touch/adapt/change_to_* logic matches; no fixes.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    Added loss exit (not in the source): a completed-bar breach of ``stop_loss_pct`` from
    the actual average fill (``avg_px_open``) cancels open orders and closes reduce-only
    through a persistent latch until flat with nothing pending; a position without a
    strategy record is closed the same way. A flip closes first and opens the new side
    only after ``on_position_closed`` proves the account flat.
    """

    def __init__(self, config: TouchMinAmaTrendFlipConfig) -> None:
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
        self._scma = _ScmaTracker(int(config.smoothing))
        self._mal_history: list[int] = []
        self._opens: deque[float] = deque(maxlen=250)
        self._highs: deque[float] = deque(maxlen=250)
        self._lows: deque[float] = deque(maxlen=250)
        self._closes: deque[float] = deque(maxlen=250)
        self._prev_uptrend_flag = False
        self._prev_downtrend_flag = False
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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        long_sig, short_sig = self._advance(bar, trade=True)
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_exit = in_position and self._loss_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_exit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending() or (not long_sig and not short_sig):
            return
        if long_sig and not is_long:
            self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif short_sig and not is_short:
            self._stage(OrderSide.SELL, close, opposite_open=is_long)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._opens.append(open_)
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)

        lookback = int(self.config.lookback)
        if len(self._closes) < lookback + 2:
            return False, False

        prev_mal = self._mal_history[-1] if self._mal_history else int(self.config.start_period)
        closes = list(self._closes)

        def avg(length: int) -> float:
            return sum(closes[-length:]) / length

        cma = avg(prev_mal)
        cma_p1 = avg(prev_mal + 1)
        cma_m1 = avg(max(prev_mal - 1, 1))

        def bull(o: float, c: float) -> bool:
            return c > o

        def wick_touch(level: float, idx: int) -> bool:
            o, h, l, c = self._opens[idx], self._highs[idx], self._lows[idx], self._closes[idx]
            if bull(o, c):
                return (c <= level <= h) or (l <= level <= o)
            return (o <= level <= h) or (l <= level <= c)

        def body_touch(level: float, idx: int) -> bool:
            o, c = self._opens[idx], self._closes[idx]
            if bull(o, c):
                return o < level < c
            return c < level < o

        start_idx = len(closes) - lookback
        d = d_p1 = d_m1 = d_b = d_p1_b = d_m1_b = 0
        for idx in range(start_idx, len(closes)):
            if wick_touch(cma, idx):
                d += 1
            if wick_touch(cma_p1, idx):
                d_p1 += 1
            if wick_touch(cma_m1, idx):
                d_m1 += 1
            if body_touch(cma, idx):
                d_b += 1
            if body_touch(cma_p1, idx):
                d_p1_b += 1
            if body_touch(cma_m1, idx):
                d_m1_b += 1

        any_body_touch = d_b > 0 or d_p1_b > 0 or d_m1_b > 0
        no_wick_touch = d <= 0 and d_p1 <= 0 and d_m1 <= 0
        if d >= d_p1 and d >= d_m1:
            wick_maximized = prev_mal
        elif d_p1 >= d and d_p1 >= d_m1:
            wick_maximized = prev_mal + 1
        elif d_m1 >= d and d_m1 >= d_p1:
            wick_maximized = prev_mal - 1
        else:
            wick_maximized = prev_mal

        prev_cma = sum(closes[-prev_mal - 1 : -1]) / prev_mal if len(closes) > prev_mal else cma
        up = cma > prev_cma
        down = cma < prev_cma
        against_trend = (up and close < cma) or (down and close > cma)

        if no_wick_touch or against_trend:
            new_mal = prev_mal - 1
        elif any_body_touch:
            new_mal = prev_mal + 1
        else:
            new_mal = wick_maximized
        self._mal_history.append(max(2, min(200, new_mal)))

        scma, prev_scma = self._scma.update(cma)
        if prev_scma is None:
            return False, False

        uptrend = scma > prev_scma
        downtrend = scma < prev_scma
        uptrending = close > scma and uptrend
        downtrending = close < scma and downtrend
        long_sig = uptrending and self._prev_downtrend_flag
        short_sig = downtrending and self._prev_uptrend_flag
        self._prev_uptrend_flag = uptrend
        self._prev_downtrend_flag = downtrend
        if not trade:
            return False, False
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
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

    def _fill_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _loss_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._fill_price()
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

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the open side first; the new side is sized only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._scma = _ScmaTracker(int(self.config.smoothing))
        self._mal_history.clear()
        self._opens.clear()
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._prev_uptrend_flag = False
        self._prev_downtrend_flag = False
        self._exit_pending = False
        self._deferred_entry = None
