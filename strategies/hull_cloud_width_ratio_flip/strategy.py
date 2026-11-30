from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _wma(values: list[float], period: int) -> float | None:
    if len(values) < period:
        return None
    window = values[-period:]
    weights = range(1, period + 1)
    denom = sum(weights)
    return sum(value * weight for value, weight in zip(window, weights)) / denom


STRATEGY_SLUG = "hull-cloud-width-ratio-flip"


class HullCloudWidthRatioFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    hull_period: PositiveInt = 210
    cloud_width: PositiveFloat = 200.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class HullCloudWidthRatioFlip(Strategy):
    """Hull cloud width ratio long/short flip.

    FMZ index 5189 (缓冲布林带动量震荡移动平均线交易策略…Buffered-Bollinger-Bands.md).
    Executable Pine is ``Hull Moving Average Cloud v2``: Hull MA cloud with ``Width`` offset,
    ``c1/c2`` ratio rails vs ``ohlc4``, long when prior close is above both rails, short when
    below both; exit long below ``c2``, exit short above ``c2``. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. ``cloud_width`` keeps Pine literal points on daily BTC scale.
    Managed ``order_fraction`` replaces ``default_qty_value=100`` percent-of-equity sizing.
    Review 2026-08-20: entry/exit use prior/current ``ohlc4`` (Pine ``price``), not bar close.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. When a position must be closed first (flip or same-bar
    re-entry after a rail exit) the close is reduce-only and the new entry is deferred to
    ``on_position_closed``, which opens only when the account is flat with no pending
    orders. The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only
    when a signal bar breaches the percentage from the actual average entry price, then
    latches (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: HullCloudWidthRatioFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        half = max(1, round(int(config.hull_period) / 2))
        hull_len = int(config.hull_period)
        sqn = max(1, round(math.sqrt(hull_len)))
        self._half = half
        self._hull_len = hull_len
        self._sqn = sqn
        max_hist = hull_len + sqn + 5
        self._ohlc4: deque[float] = deque(maxlen=max_hist)
        self._diff_hist: deque[float] = deque(maxlen=sqn + 2)
        self._diff1_hist: deque[float] = deque(maxlen=sqn + 2)
        self._n1_hist: deque[float] = deque(maxlen=3)
        self._n2_hist: deque[float] = deque(maxlen=3)
        self._prev_ohlc4: float | None = None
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
        ohlc4 = self._bar_ohlc4(bar)
        rails = self._advance(bar, trade=True)
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                self._prev_ohlc4 = ohlc4
                return
            is_long = is_short = False
        if rails is None or self._prev_ohlc4 is None or self._has_pending():
            self._prev_ohlc4 = ohlc4
            return

        c1, c2 = rails
        prev_ohlc4 = self._prev_ohlc4
        closing = False

        if is_long and ohlc4 < c2:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
            closing = True
        if is_short and ohlc4 > c2:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_short = False
            closing = True

        side: OrderSide | None = None
        if prev_ohlc4 > c2 and prev_ohlc4 > c1:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                closing = True
            if not is_long:
                side = OrderSide.BUY
        elif prev_ohlc4 < c1 and prev_ohlc4 < c2:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                closing = True
            if not is_short:
                side = OrderSide.SELL

        if side is not None:
            if closing:
                # Open only once the closed side is actually flat with nothing pending.
                self._deferred_entry = (side, ohlc4)
            else:
                self._enter(side, ohlc4)

        self._prev_ohlc4 = ohlc4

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
        """Stop is rebuilt from the cached average entry each bar, so it survives restarts."""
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

    @staticmethod
    def _bar_ohlc4(bar: Bar) -> float:
        return (
            bar.open.as_double()
            + bar.high.as_double()
            + bar.low.as_double()
            + bar.close.as_double()
        ) / 4.0

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[float, float] | None:
        ohlc4 = self._bar_ohlc4(bar)
        self._ohlc4.append(ohlc4)
        prices = list(self._ohlc4)
        if len(prices) < self._hull_len + 1:
            return None

        n2ma = _wma(prices, self._half)
        nma = _wma(prices, self._hull_len)
        if n2ma is None or nma is None:
            return None
        diff = 2.0 * n2ma - nma

        lagged = prices[:-1]
        n2ma1 = _wma(lagged, self._half)
        nma1 = _wma(lagged, self._hull_len)
        if n2ma1 is None or nma1 is None:
            return None
        diff1 = 2.0 * n2ma1 - nma1

        self._diff_hist.append(diff)
        self._diff1_hist.append(diff1)
        n1 = _wma(list(self._diff_hist), self._sqn)
        n2 = _wma(list(self._diff1_hist), self._sqn)
        if n1 is None or n2 is None:
            return None

        self._n1_hist.append(n1)
        self._n2_hist.append(n2)
        if len(self._n1_hist) < 2 or len(self._n2_hist) < 2:
            return None

        prev_n1 = self._n1_hist[-2]
        prev_n2 = self._n2_hist[-2]
        if prev_n2 == 0.0:
            return None

        hull_line = n1 - (prev_n1 / prev_n2)
        width = float(self.config.cloud_width)
        hull_retracted = hull_line - width if n1 > n2 else hull_line + width

        prev_price = prices[-2]
        if prev_price == 0.0:
            return None
        c1 = (hull_retracted * n1) / prev_price
        c2 = (hull_retracted * n2) / prev_price
        return c1, c2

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
        self._ohlc4.clear()
        self._diff_hist.clear()
        self._diff1_hist.clear()
        self._n1_hist.clear()
        self._n2_hist.clear()
        self._prev_ohlc4 = None
        self._exit_pending = False
        self._deferred_entry = None
