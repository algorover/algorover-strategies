from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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


STRATEGY_SLUG = "three-line-strike-flip"


@dataclass(frozen=True)
class OhlcBar:
    open: float
    close: float


def _candle_color(bar: OhlcBar) -> int:
    if bar.close > bar.open:
        return 1
    if bar.close < bar.open:
        return -1
    return 0


def _is_engulfing(bars: list[OhlcBar], *, bearish: bool) -> bool:
    if len(bars) < 2:
        return False
    prev = bars[-2]
    curr = bars[-1]
    size_prev = prev.close - prev.open
    size_curr = curr.close - curr.open
    if abs(size_curr) <= abs(size_prev):
        return False
    if bearish:
        return _candle_color(curr) < 0 and _candle_color(prev) > 0
    return _candle_color(curr) > 0 and _candle_color(prev) < 0


def is_3ls_bull(bars: list[OhlcBar]) -> bool:
    if len(bars) < 5:
        return False
    c1, c2, c3 = bars[-4], bars[-3], bars[-2]
    setup = (
        _candle_color(c1) < 0
        and _candle_color(c2) < 0
        and _candle_color(c3) < 0
    )
    return setup and _is_engulfing(bars[-2:], bearish=False)


def is_3ls_bear(bars: list[OhlcBar]) -> bool:
    if len(bars) < 5:
        return False
    c1, c2, c3 = bars[-4], bars[-3], bars[-2]
    setup = (
        _candle_color(c1) > 0
        and _candle_color(c2) > 0
        and _candle_color(c3) > 0
    )
    return setup and _is_engulfing(bars[-2:], bearish=True)


class ThreeLineStrikeFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    allow_bull_3ls: bool = True
    allow_bear_3ls: bool = True
    warmup_days: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class ThreeLineStrikeFlip(Strategy):
    """Three Line Strike candlestick pattern entries with flip on opposite signal.

    FMZ index 3290 (Multi-Candlestick-Pattern-Based-Triple-Strike-Quantitative-Trading-Strategy.md).
    Bullish/bearish 3LS (three same-color candles + engulfing reversal) trigger long/short.
    Engulfing-only entries disabled (Pine defaults). Source ``period: 1d`` on
    ``1-DAY-LAST-EXTERNAL``. ``order_fraction`` of initial capital (Runtime exposure cap) replaces percent-of-equity sizing;
    reversals close first and reopen once flat; a percent stop from the actual entry is added.
    """

    def __init__(self, config: ThreeLineStrikeFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._bars: deque[OhlcBar] = deque(maxlen=5)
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
            self._append(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._append(bar)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if self._exit_pending and self._latch_exit(is_long or is_short):
            return
        if (is_long or is_short) and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._latch_exit(True)
            return
        if self._has_pending() or len(self._bars) < 5:
            return
        bars = list(self._bars)
        bull = self.config.allow_bull_3ls and is_3ls_bull(bars)
        bear = self.config.allow_bear_3ls and is_3ls_bear(bars)
        if not bull and not bear:
            return
        side = OrderSide.BUY if bull else OrderSide.SELL
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        close = bar.close.as_double()
        if is_long or is_short:
            # Reversal: close reduce-only first, open the new side once flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def _append(self, bar: Bar) -> None:
        self._bars.append(
            OhlcBar(open=bar.open.as_double(), close=bar.close.as_double()),
        )

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._on_flat()
        if self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

    def _on_flat(self) -> None:
        """No per-position state to clear."""

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending.

        Returns True while the exit is still in progress; no entry on this path.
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._bars.clear()
