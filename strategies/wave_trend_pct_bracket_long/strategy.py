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


STRATEGY_SLUG = "wave-trend-pct-bracket-long"


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def wave_trend_ci(*, ap: float, esa: float, d: float) -> float:
    if d <= 0.0:
        return 0.0
    return (ap - esa) / (0.015 * d)


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class WaveTrendPctBracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    channel_length: PositiveInt = 10
    average_length: PositiveInt = 21
    signal_length: PositiveInt = 4
    entry_wt1_max: float = -40.0
    exit_wt1_min: float = 0.0
    tp1_pct: PositiveFloat = 3.0
    tp2_pct: PositiveFloat = 5.0
    tp3_pct: PositiveFloat = 6.0
    tp4_pct: PositiveFloat = 8.0
    stop_loss_pct: PositiveFloat = 5.0
    tp_close_fraction: PositiveFloat = 0.05
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 30


class WaveTrendPctBracketLong(Strategy):
    """WaveTrend long entry with layered percent take-profits and stop.

    FMZ index 4073 (Multi-Timeframe-Take-Profit-Strategy.md). Default ``takepercent=true``:
    long on ``crossover(wt1, wt2)`` with ``wt1 < -40``; layered TP at 3/5/6/8% (5% qty each)
    and 5% stop; close remainder on ``crossunder(wt1, wt2)`` when ``wt1 > 0``. MTF EMA TP
    mode disabled (``takemtf=false`` default). Source ``period: 5m`` →
    ``5-MINUTE-LAST-EXTERNAL``.

    V3: opening size is managed ``order_fraction`` sizing under the Runtime exposure
    snapshot; partial take-profits close a fraction of the actual position reduce-only;
    the source stop (rebuilt from ``avg_px_open`` after a restart) latches reduce-only
    closes until flat.
    """

    def __init__(self, config: WaveTrendPctBracketLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._esa: float | None = None
        self._d: float | None = None
        self._tci: float | None = None
        self._wt1_history: deque[float] = deque(maxlen=int(config.signal_length))
        self._entry_price = 0.0
        self._tp_levels: list[float] = []
        self._tp_hit: list[bool] = []
        self._stop_price = 0.0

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
        prior = self._snapshot()
        self._update(bar)
        state = self._snapshot()

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = False
            self._clear_brackets()
        if prior is None or state is None:
            return

        if is_long:
            self._check_partial_tp(high)

        sell = crossed_under(prior["wt1"], prior["wt2"], state["wt1"], state["wt2"])
        if sell and state["wt1"] > float(self.config.exit_wt1_min) and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_brackets()
            is_long = False

        if self._has_pending():
            return

        buy = (
            crossed_over(prior["wt1"], prior["wt2"], state["wt1"], state["wt2"])
            and state["wt1"] < float(self.config.entry_wt1_max)
        )
        if buy and not is_long and self._enter(OrderSide.BUY, close):
            self._set_brackets(close)

    def _set_brackets(self, anchor: float) -> None:
        """Source stop and layered take-profit levels from an entry anchor."""
        self._entry_price = anchor
        self._stop_price = anchor * (1.0 - float(self.config.stop_loss_pct) / 100.0)
        self._tp_levels = [
            anchor * (1.0 + float(self.config.tp1_pct) / 100.0),
            anchor * (1.0 + float(self.config.tp2_pct) / 100.0),
            anchor * (1.0 + float(self.config.tp3_pct) / 100.0),
            anchor * (1.0 + float(self.config.tp4_pct) / 100.0),
        ]
        self._tp_hit = [False, False, False, False]

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Source percent stop; rebuilt from ``avg_px_open`` when bracket state is missing."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or not is_long:
            # No strategy position record (or a net short in a long-only strategy): exit.
            return True
        if self._stop_price <= 0.0 or not self._tp_levels:
            entry = float(positions[0].avg_px_open)
            if entry <= 0.0:
                return True
            self._set_brackets(entry)
        return low <= self._stop_price

    def _check_partial_tp(self, high: float) -> None:
        if not self._tp_levels or not self.portfolio.is_net_long(self.config.instrument_id):
            return
        fraction = float(self.config.tp_close_fraction)
        for i, level in enumerate(self._tp_levels):
            if not self._tp_hit[i] and high >= level:
                self._tp_hit[i] = True
                self._close_fraction(fraction)

    def _close_fraction(self, fraction: float) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        pos = positions[0]
        raw = float(pos.quantity) * fraction
        if raw <= 0.0:
            return
        try:
            qty = self.instrument.make_qty(raw, round_down=True)
        except (ValueError, AttributeError):
            return
        if qty is None or qty.as_double() <= 0.0:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=qty,
                reduce_only=True,
            ),
        )

    def _snapshot(self) -> dict[str, float] | None:
        if self._tci is None or len(self._wt1_history) < self.config.signal_length:
            return None
        wt2 = sum(self._wt1_history) / len(self._wt1_history)
        return {"wt1": float(self._tci), "wt2": float(wt2)}

    def _update(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        ap = (high + low + close) / 3.0
        n1 = int(self.config.channel_length)
        n2 = int(self.config.average_length)
        self._esa = ema_next(self._esa, ap, n1)
        self._d = ema_next(self._d, abs(ap - self._esa), n1)
        ci = wave_trend_ci(ap=ap, esa=self._esa, d=self._d)
        self._tci = ema_next(self._tci, ci, n2)
        if self._tci is not None:
            self._wt1_history.append(self._tci)

    def _clear_brackets(self) -> None:
        self._entry_price = 0.0
        self._tp_levels = []
        self._tp_hit = []
        self._stop_price = 0.0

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

    def _qty(self, price: float, strategy_size_multiplier: float = 1.0):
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
                strategy_size_multiplier=strategy_size_multiplier,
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

    def _on_flat(self) -> None:
        """Clear per-position bracket state once the position is closed."""
        if self._is_flat():
            self._clear_brackets()

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._esa = None
        self._d = None
        self._tci = None
        self._wt1_history.clear()
        self._clear_brackets()
