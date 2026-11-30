from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _wma(values: deque[float], period: int) -> float | None:
    if len(values) < period:
        return None
    window = list(values)[-period:]
    weights = range(1, period + 1)
    return sum(v * w for v, w in zip(window, weights)) / sum(weights)


class _NormalizedMacd:
    def __init__(
        self,
        *,
        hull_period: int,
        trigger_period: int,
        normalize_period: int,
    ) -> None:
        self._hull_period = hull_period
        self._trigger_period = trigger_period
        self._normalize_period = normalize_period
        half = max(1, round(hull_period / 2))
        self._half = half
        self._sqrt = max(1, round(math.sqrt(hull_period)))
        self._closes: deque[float] = deque(maxlen=max(hull_period + 2, normalize_period + 2))
        self._closes_lag2: deque[float] = deque(maxlen=hull_period + 2)
        self._n1_hist: deque[float] = deque(maxlen=self._sqrt + 2)
        self._n2_hist: deque[float] = deque(maxlen=self._sqrt + 2)
        self._mac_norm_hist: deque[float] = deque(maxlen=normalize_period + 2)
        self._mac_norm2_hist: deque[float] = deque(maxlen=trigger_period + 2)
        self.mac_norm = 0.0
        self.trigger = 0.0
        self.teh = 0.0
        self.n1 = 0.0
        self.n2 = 0.0
        self._prev_mac_norm: float | None = None
        self._prev2_mac_norm: float | None = None
        self._prev_trigger: float | None = None
        self._prev_teh: float | None = None
        self._prev_n2: float | None = None
        self._initialized = False

    def update(self, ohlc4: float) -> None:
        self._closes.append(ohlc4)
        if len(self._closes) >= 3:
            self._closes_lag2.append(self._closes[-3])
        if len(self._closes) < self._hull_period or len(self._closes_lag2) < self._hull_period:
            return

        n2ma = 2.0 * (_wma(self._closes, self._half) or 0.0) - (_wma(self._closes, self._hull_period) or 0.0)
        nma = _wma(self._closes, self._hull_period) or 0.0
        diff = n2ma - nma
        n2ma1 = 2.0 * (_wma(self._closes_lag2, self._half) or 0.0) - (
            _wma(self._closes_lag2, self._hull_period) or 0.0
        )
        nma1 = _wma(self._closes_lag2, self._hull_period) or 0.0
        diff1 = n2ma1 - nma1

        self._n1_hist.append(diff)
        self._n2_hist.append(diff1)
        n1 = _wma(self._n1_hist, self._sqrt)
        n2 = _wma(self._n2_hist, self._sqrt)
        if n1 is None or n2 is None:
            return
        self.n1 = n1
        self.n2 = n2

        sh, lon = n1, n2
        ratio = min(sh, lon) / max(sh, lon) if max(sh, lon) != 0.0 else 1.0
        mac = (2.0 - ratio - 1.0) if sh > lon else (ratio - 1.0)

        self._mac_norm_hist.append(mac)
        if self._normalize_period >= 2 and len(self._mac_norm_hist) >= self._normalize_period:
            window = list(self._mac_norm_hist)[-self._normalize_period:]
            lo = min(window)
            hi = max(window)
            mac_norm = ((mac - lo) / (hi - lo + 1e-6) * 2.0) - 1.0
        else:
            mac_norm = mac

        self._prev2_mac_norm = self._prev_mac_norm
        self._prev_mac_norm = self.mac_norm
        self.mac_norm = mac_norm
        self._mac_norm2_hist.append(mac_norm)

        trigger = _wma(self._mac_norm2_hist, self._trigger_period)
        if trigger is None:
            return
        self._prev_trigger = self.trigger
        self.trigger = trigger

        if self._prev_mac_norm is not None and self._prev2_mac_norm is not None:
            self._prev_teh = self.teh
            self.teh = self.mac_norm + self._prev2_mac_norm - self._prev_mac_norm

        self._prev_n2 = n2
        self._initialized = True

    @property
    def initialized(self) -> bool:
        return self._initialized

    @property
    def prev_trigger(self) -> float | None:
        return self._prev_trigger

    @property
    def prev_teh(self) -> float | None:
        return self._prev_teh

    @property
    def prev_n2(self) -> float | None:
        return self._prev_n2

    def reset(self) -> None:
        self.__init__(
            hull_period=self._hull_period,
            trigger_period=self._trigger_period,
            normalize_period=self._normalize_period,
        )


STRATEGY_SLUG = "normalized-macd-hma-gate"


class NormalizedMacdHmaGateConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    hull_period: PositiveInt = 21
    trigger_period: PositiveInt = 34
    normalize_period: PositiveInt = 50
    stop_loss_pct: PositiveFloat = 1.4
    take_profit_pct: PositiveFloat = 0.1
    max_open_trades: PositiveInt = 1
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class NormalizedMacdHmaGate(Strategy):
    """Normalized MACD with Hull trend gate and percent PnL exits.

    FMZ index 3396 (Quantitative-Trading-Strategy-Based-on-Normalized-MACD.md).
    Pine long when ``Trigger<0 and teh>Trigger and MacNorm>Trigger`` with Hull
    ``n1>=n2``; short symmetric; close on percent PnL or ``teh``/``Trigger``/Hull
    cross. Pine dollar SL/TP converted to ``stop_loss_pct``/``take_profit_pct``
    (B-class). Source ``period: 6h`` → ``6-HOUR-LAST-EXTERNAL``.
    Review 2026-08-14: ``Trigger`` is ``wma(MacNorm2, tsp)`` not SMA(raw Mac).

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and exposure gate; the
    source percent stop from ``avg_px_open`` is kept, a net position without a
    strategy position record is closed through an exit latch, and reversals or
    same-bar re-entries open only after the reduce-only close leaves the account flat.
    """

    def __init__(self, config: NormalizedMacdHmaGateConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_bar_type = config.bar_type
        self._macd = _NormalizedMacd(
            hull_period=int(config.hull_period),
            trigger_period=int(config.trigger_period),
            normalize_period=int(config.normalize_period),
        )
        self._open_trades = 0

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
        # A reversal that could not open before the next bar is stale; the new bar decides.
        self._deferred_entry = None
        if self._record_exit():
            self._advance(bar, trade=False)
            return
        self._advance(bar, trade=True)

    def _record_exit(self) -> bool:
        """Close a net position that has no strategy position record (e.g. after restart).

        Without ``avg_px_open`` the percent stop cannot be rebuilt, so the position is
        closed through the exit latch instead of being held unprotected.
        """
        trade_id = self.config.instrument_id
        in_position = self.portfolio.is_net_long(trade_id) or self.portfolio.is_net_short(trade_id)
        missing = in_position and not self.cache.positions_open(
            instrument_id=trade_id, strategy_id=self.id,
        )
        if self._exit_pending or missing:
            return self._latch_exit(in_position)
        return False

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float] | None:
        o = bar.open.as_double()
        h = bar.high.as_double()
        l = bar.low.as_double()
        c = bar.close.as_double()
        ohlc4 = (o + h + l + c) / 4.0
        self._macd.update(ohlc4)
        if not self._macd.initialized:
            return None

        mac_norm = self._macd.mac_norm
        trigger = self._macd.trigger
        teh = self._macd.teh
        n1 = self._macd.n1
        n2 = self._macd.n2
        prev_trigger = self._macd.prev_trigger
        prev_teh = self._macd.prev_teh
        prev_n2 = self._macd.prev_n2

        if not trade or self._has_pending():
            return {"mac_norm": mac_norm, "trigger": trigger}

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        closing = False

        if is_long:
            pnl_pct = self._unrealized_pct(c)
            close_long = (
                pnl_pct is not None
                and (
                    pnl_pct <= -float(self.config.stop_loss_pct)
                    or pnl_pct >= float(self.config.take_profit_pct)
                    or (
                        prev_trigger is not None
                        and prev_teh is not None
                        and prev_n2 is not None
                        and prev_teh < prev_trigger
                        and n1 < prev_n2
                    )
                )
            )
            if close_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._open_trades = 0
                is_long = False
                closing = True

        if is_short:
            pnl_pct = self._unrealized_pct(c)
            close_short = (
                pnl_pct is not None
                and (
                    pnl_pct <= -float(self.config.stop_loss_pct)
                    or pnl_pct >= float(self.config.take_profit_pct)
                    or (
                        prev_trigger is not None
                        and prev_teh is not None
                        and prev_n2 is not None
                        and prev_teh > prev_trigger
                        and n1 > prev_n2
                    )
                )
            )
            if close_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._open_trades = 0
                is_short = False
                closing = True

        long_cond = (
            trigger < 0.0
            and teh > trigger
            and mac_norm > trigger
            and self._open_trades < int(self.config.max_open_trades)
        )
        short_cond = (
            trigger > 0.0
            and teh < trigger
            and mac_norm < trigger
            and self._open_trades < int(self.config.max_open_trades)
        )

        # Entries open only when flat with nothing pending: after a same-bar exit the
        # entry is deferred until the reduce-only close fills; an opposite position is
        # closed reduce-only first by _reverse_to.
        if long_cond and not is_long:
            if closing:
                self._deferred_entry = (OrderSide.BUY, c)
            else:
                self._reverse_to(OrderSide.BUY, c)
        elif short_cond and not is_short:
            if closing:
                self._deferred_entry = (OrderSide.SELL, c)
            else:
                self._reverse_to(OrderSide.SELL, c)

        return {"mac_norm": mac_norm, "trigger": trigger}

    def _unrealized_pct(self, mark: float) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        pos = positions[0]
        entry = float(pos.avg_px_open)
        if entry <= 0.0:
            return None
        if pos.is_long:
            return (mark - entry) / entry * 100.0
        return (entry - mark) / entry * 100.0

    def _is_in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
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

    def _reverse_to(self, side: OrderSide, price: float) -> None:
        """Open from flat, or close the opposite position first and open once flat."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            # Close reduce-only first; the new side opens only once flat with nothing pending.
            self._deferred_entry = (side, price)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        self._try_deferred_entry()

    def on_order_canceled(self, event) -> None:
        self._try_deferred_entry()

    def _try_deferred_entry(self) -> None:
        deferred = self._deferred_entry
        if deferred is None or self._exit_pending:
            return
        if self._is_in_position() or self._has_pending():
            return
        self._deferred_entry = None
        side, price = deferred
        self._enter(side, price)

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
            self._open_trades = 1

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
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
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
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
        self._macd.reset()
        self._open_trades = 0
