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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "turtle-dual-channel-flip"


class TurtleDualChannelFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    enter_fast: PositiveInt = 20
    exit_fast: PositiveInt = 10
    enter_slow: PositiveInt = 55
    exit_slow: PositiveInt = 20
    warmup_days: PositiveInt = 70
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class TurtleDualChannelFlip(Strategy):
    """Dual-system Donchian turtle entries with per-system channel exits.

    FMZ index 3578 (基于简单移动平均线的海龟交易策略Turtle-Trading-Strategy-Based-on-Simple-Moving-Average.md).
    Executable Pine: fast (20/10) and slow (55/20) Donchian breakouts with independent
    ``strategy.entry`` / ``strategy.close`` legs. NETTING maps separate legs to shared
    position flags per system. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    ``notional_fraction`` replaces Pine default sizing.

    Review 2026-08-17: channel lookback required ``len(prev) >= n`` (deque ``maxlen``
    cannot satisfy ``n+1``); same-bar long (or short) sets every matching system flag.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). An
    opposite entry is ignored while a position is open (no same-bar reversal, as in the
    source). The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only
    when a completed bar breaches the percentage from the actual average entry, clears the
    system flags and latches until flat with nothing pending.
    """

    def __init__(self, config: TurtleDualChannelFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        max_len = max(
            config.enter_fast,
            config.exit_fast,
            config.enter_slow,
            config.exit_slow,
        )
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._highs: deque[float] = deque(maxlen=max_len)
        self._lows: deque[float] = deque(maxlen=max_len)
        self._fast_long = False
        self._fast_short = False
        self._slow_long = False
        self._slow_short = False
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        sig = self._signals(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            # Forced exit: the per-system flags describe a position that is being closed.
            self._fast_long = self._slow_long = self._fast_short = self._slow_short = False
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if sig is None:
            return

        close = bar.close.as_double()

        closed = False
        if is_long:
            if (self._fast_long and sig["exit_fast_long"]) or (self._slow_long and sig["exit_slow_long"]):
                if self._fast_long and sig["exit_fast_long"]:
                    self._fast_long = False
                if self._slow_long and sig["exit_slow_long"]:
                    self._slow_long = False
                if not self._fast_long and not self._slow_long:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    closed = True
        elif is_short:
            if (self._fast_short and sig["exit_fast_short"]) or (self._slow_short and sig["exit_slow_short"]):
                if self._fast_short and sig["exit_fast_short"]:
                    self._fast_short = False
                if self._slow_short and sig["exit_slow_short"]:
                    self._slow_short = False
                if not self._fast_short and not self._slow_short:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    closed = True

        if closed or self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if (sig["enter_fast_long"] or sig["enter_slow_long"]) and not is_short:
            if sig["enter_fast_long"]:
                self._fast_long = True
            if sig["enter_slow_long"]:
                self._slow_long = True
            if not is_long:
                self._enter(OrderSide.BUY, close)
        elif (sig["enter_fast_short"] or sig["enter_slow_short"]) and not is_long:
            if sig["enter_fast_short"]:
                self._fast_short = True
            if sig["enter_slow_short"]:
                self._slow_short = True
            if not is_short:
                self._enter(OrderSide.SELL, close)

    def _signals(self, bar: Bar) -> dict[str, bool] | None:
        return self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_highs = list(self._highs)
        prev_lows = list(self._lows)
        self._highs.append(high)
        self._lows.append(low)

        ef = int(self.config.enter_fast)
        xf = int(self.config.exit_fast)
        es = int(self.config.enter_slow)
        xs = int(self.config.exit_slow)
        need = max(es, ef, xf, xs)
        if len(prev_highs) < need or len(prev_lows) < need:
            return None

        def _max_prev(window: int) -> float | None:
            if len(prev_highs) < window:
                return None
            return max(prev_highs[-window:])

        def _min_prev(window: int) -> float | None:
            if len(prev_lows) < window:
                return None
            return min(prev_lows[-window:])

        fast_l = _max_prev(ef)
        fast_lc = _min_prev(xf)
        fast_s = _min_prev(ef)
        fast_sc = _max_prev(xf)
        slow_l = _max_prev(es)
        slow_lc = _min_prev(xs)
        slow_s = _min_prev(es)
        slow_sc = _max_prev(xs)

        if None in (fast_l, fast_lc, fast_s, fast_sc, slow_l, slow_lc, slow_s, slow_sc):
            return None
        if not trade:
            return None

        return {
            "enter_fast_long": high > fast_l,
            "exit_fast_long": low <= fast_lc,
            "enter_fast_short": low < fast_s,
            "exit_fast_short": high >= fast_sc,
            "enter_slow_long": high > slow_l,
            "exit_slow_long": low <= slow_lc,
            "enter_slow_short": low < slow_s,
            "exit_slow_short": high >= slow_sc,
        }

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

        Returns True while the exit is still in progress; no entry on this path.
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
        """Size one opening order from the Runtime snapshot (current equity, gross, reservations)."""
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
        self._exit_pending = False
        self._highs.clear()
        self._lows.clear()
        self._fast_long = False
        self._fast_short = False
        self._slow_long = False
        self._slow_short = False
