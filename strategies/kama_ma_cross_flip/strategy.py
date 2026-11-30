from __future__ import annotations

from collections import deque
from datetime import timedelta
import math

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


STRATEGY_SLUG = "kama-ma-cross-flip"


def wma(values: list[float], length: int) -> float:
    window = values[-length:]
    weights = range(1, len(window) + 1)
    return sum(value * weight for value, weight in zip(window, weights, strict=True)) / sum(weights)


def pine_kama_step(
    *,
    hl2: float,
    prev_kama: float,
    closes: list[float],
    length: int,
) -> float:
    volatility = sum(abs(closes[i] - closes[i - 1]) for i in range(1, len(closes)))
    change = abs(closes[-1] - closes[-length])
    er = change / volatility if volatility != 0.0 else 0.0
    sc = pow((er * (0.666666 - 0.064516)) + 0.064516, 2)
    return prev_kama + sc * (hl2 - prev_kama)


class KamaMaCrossFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    kama_period: PositiveInt = 8
    ma_period: PositiveInt = 7
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.39


class KamaMaCrossFlip(Strategy):
    """KAMA vs WMA crossover trend with separate long/short legs.

    FMZ index 3110 — 基于卡马和均线的趋势跟踪策略Kama-and-Moving-Average-Based-Trend-Following-Strategy.md.
    Pine ``n1 > n2`` opens KAMAL long; ``close < kama and n1 < n2`` closes long. Short KAMAS
    symmetric. KAMA uses ``hl2`` source per executable Pine. Bar TF: source ``period: 45m``
    unsupported on Binance → ``1-HOUR-LAST-EXTERNAL``. With one netting position the long
    and short legs reduce to a flip: ``n1 > n2`` targets long, otherwise
    ``close < kama and n1 < n2`` targets short.

    Managed runtime: opening orders go only through the shared capital-fraction
    decision with the Runtime exposure snapshot. An opposite signal closes the open
    position reduce-only first and defers the new entry until ``on_position_closed``
    proves the account flat with no pending orders. The added ``stop_loss_pct`` loss
    exit (not in the source) closes reduce-only when a completed bar breaches the
    percentage from the actual average entry price, then latches (cancel open orders,
    keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: KamaMaCrossFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        period = int(config.ma_period)
        self._half = max(1, round(period / 2))
        self._sqn = max(1, round(math.sqrt(period)))
        self._period = period
        self._kama_period = int(config.kama_period)
        maxlen = max(period + self._sqn + 2, self._kama_period + 2)
        self._closes: deque[float] = deque(maxlen=maxlen)
        self._diffs: deque[float] = deque(maxlen=self._sqn)
        self._diff1s: deque[float] = deque(maxlen=self._sqn)
        self._kama = 0.0
        self._n1 = 0.0
        self._n2 = 0.0
        self._ready = False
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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        close, kama, n1, n2 = self._advance(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )):
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if not self._ready or self._has_pending():
            return
        if n1 > n2:
            side = OrderSide.BUY
        elif close < kama and n1 < n2:
            side = OrderSide.SELL
        else:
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
        """Percent stop from the actual average fill; a missing record fails closed."""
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

    def _advance(self, bar: Bar) -> tuple[float, float, float, float]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        hl2 = (high + low) / 2.0
        self._closes.append(close)

        if len(self._closes) >= self._kama_period + 1:
            closes = list(self._closes)
            self._kama = pine_kama_step(
                hl2=hl2,
                prev_kama=self._kama,
                closes=closes[-self._kama_period - 1:],
                length=self._kama_period,
            )

        if len(self._closes) >= self._period:
            closes = list(self._closes)
            prev_closes = closes[:-1]
            diff = 2.0 * wma(closes, self._half) - wma(closes, self._period)
            self._diffs.append(diff)
            if len(prev_closes) >= self._period:
                diff1 = 2.0 * wma(prev_closes, self._half) - wma(prev_closes, self._period)
                self._diff1s.append(diff1)

        if len(self._diffs) >= self._sqn and len(self._diff1s) >= self._sqn:
            self._n1 = wma(list(self._diffs), self._sqn)
            self._n2 = wma(list(self._diff1s), self._sqn)
            self._ready = True

        return close, self._kama, self._n1, self._n2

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
        self._exit_pending = False
        self._deferred_entry = None
        self._closes.clear()
        self._diffs.clear()
        self._diff1s.clear()
        self._kama = 0.0
        self._n1 = 0.0
        self._n2 = 0.0
        self._ready = False
