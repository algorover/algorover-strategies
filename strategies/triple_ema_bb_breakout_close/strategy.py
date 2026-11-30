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


STRATEGY_SLUG = "triple-ema-bb-breakout-close"


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def stdev(values: deque[float]) -> float:
    if len(values) < 2:
        return 0.0
    window = list(values)
    mean = sum(window) / len(window)
    var = sum((v - mean) ** 2 for v in window) / len(window)
    return var**0.5


class TripleEmaBbBreakoutCloseConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 75
    deviation: PositiveFloat = 1.9
    breakout_mode: bool = True
    warmup_days: PositiveInt = 120
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class TripleEmaBbBreakoutClose(Strategy):
    """Triple-smoothed EMA Bollinger breakout with three-bar band re-entry exit.

    FMZ index 3490 (Multi-timeframe-Trading-Strategy-with-Bollinger-Bands.md).
    Executable Pine ``Underworld Hunter``: ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Breakout mode (``mean=false``): long when ``close > upper``; exit after three
    consecutive closes below ``upper``; short symmetric on ``lower``. CCI plot
    shapes are omitted. Managed ``order_fraction`` sizing replaces fixed contracts.

    Review 2026-08-14: warm nested EMA chain from bar 1; first basis bar uses SMA
    seed then ``basis = ema(ema(ema(close,len),len),len)`` per Pine.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    The three-bar band exit is close-relative, so V3 adds a ``stop_loss_pct`` loss exit
    (not in the source): a completed bar low (long) / high (short) at the percentage from
    the actual average entry (``avg_px_open``) closes reduce-only and latches (cancel open
    orders, keep closing) until flat with nothing pending; a position without a strategy
    record is closed the same way. Entries still open only when flat (no reversal).
    """

    def __init__(self, config: TripleEmaBbBreakoutCloseConfig) -> None:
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
        self._exit_pending = False
        self._src_window: deque[float] = deque(maxlen=int(config.length))
        self._stdev_window: deque[float] = deque(maxlen=int(config.length))
        self._basis_initialized = False
        self._ema1: float | None = None
        self._ema2: float | None = None
        self._ema3: float | None = None
        self._basis = 0.0
        self._upper = 0.0
        self._lower = 0.0
        self._closes: deque[float] = deque(maxlen=3)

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
        bands = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._loss_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if bands is None:
            return

        close = bar.close.as_double()
        upper = bands["upper"]
        lower = bands["lower"]

        if self.config.breakout_mode:
            if is_long and len(self._closes) == 3 and all(c < upper for c in self._closes):
                self.close_all_positions(trade_id, reduce_only=True)
                is_long = False
            elif is_short and len(self._closes) == 3 and all(c > lower for c in self._closes):
                self.close_all_positions(trade_id, reduce_only=True)
                is_short = False

        if self._has_pending():
            return

        if not self.config.breakout_mode:
            return

        flat = not is_long and not is_short
        if flat and close > upper:
            self._enter(OrderSide.BUY, close)
        elif flat and close < lower:
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float] | None:
        close = bar.close.as_double()
        length = int(self.config.length)

        self._ema1 = ema_next(self._ema1, close, length)
        self._ema2 = ema_next(self._ema2, self._ema1, length)
        self._ema3 = ema_next(self._ema3, self._ema2, length)

        self._src_window.append(close)
        self._stdev_window.append(close)
        if len(self._src_window) < length:
            return None

        if not self._basis_initialized:
            self._basis = sum(self._src_window) / len(self._src_window)
            self._basis_initialized = True
        else:
            self._basis = float(self._ema3)

        dev = float(self.config.deviation) * stdev(self._stdev_window)
        self._upper = self._basis + dev
        self._lower = self._basis - dev
        if trade:
            self._closes.append(close)
        return {"upper": self._upper, "lower": self._lower, "basis": self._basis}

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._src_window.clear()
        self._stdev_window.clear()
        self._basis_initialized = False
        self._ema1 = None
        self._ema2 = None
        self._ema3 = None
        self._closes.clear()
        self._exit_pending = False
