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
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    index = round((len(ordered) - 1) * quantile)
    return ordered[index]


def quantile_trigger_state(
    closes: list[float],
    returns: list[float],
    *,
    length: int,
    upper_quantile: float,
    lower_quantile: float,
) -> tuple[bool, float | None]:
    """Return trigger (close above upper-quantile minus stdev) and trigger line."""

    if len(closes) < length or len(returns) < length:
        return False, None
    window = closes[-length:]
    ret_window = returns[-length:]
    sma = sum(window) / length
    variance = sum((x - sma) ** 2 for x in window) / length
    stdev = math.sqrt(variance)
    quant_upper = _percentile(window, upper_quantile)
    trigger_line = quant_upper - stdev
    return closes[-1] > trigger_line, trigger_line


STRATEGY_SLUG = "multi-band-quantile-trigger-long"


class MultiBandQuantileTriggerLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 20
    boll_mult: PositiveFloat = 1.0
    upper_quantile: PositiveFloat = 0.95
    lower_quantile: PositiveFloat = 0.05
    entry_confirm_bars: PositiveInt = 1
    exit_confirm_bars: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MultiBandQuantileTriggerLong(Strategy):
    """Multi-band quantile trigger long-only with confirmation counters.

    FMZ index 4116 (Multi-Band-Statistical-Trend-Analysis-Strategy.md).
    Long when close stays above the lower std-dev band of the upper quantile
    for ``entry_confirm_bars``; exit when below for ``exit_confirm_bars``.
    Power-law and Bollinger overlays are plot-only in Pine. Source ``period: 1h``
    → ``1-HOUR-LAST-EXTERNAL``.

    Managed runtime contract (Strategy Refactor V3): opening orders go only through the
    shared capital-fraction decision with the Runtime exposure snapshot, one long position
    entered only from flat with nothing pending. The added ``stop_loss_pct`` loss exit (not
    in the source) closes reduce-only when a completed hourly bar low breaches the
    percentage below the actual average entry price, then latches (cancel open orders, keep
    closing) until flat with nothing pending; no entry on that path. A position without a
    strategy position record (for example after a restart) is closed.
    """

    def __init__(self, config: MultiBandQuantileTriggerLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.upper_quantile > 1.0 or config.lower_quantile > 1.0:
            raise ValueError("quantiles must be <= 1")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.length))
        self._returns: deque[float] = deque(maxlen=int(config.length))
        self._prev_close: float | None = None
        self._entry_counter = 0
        self._exit_counter = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(bar=data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        action = self._advance(bar=bar, trade=True)
        if self._risk_exit(bar):
            return
        if action is None or self._has_pending():
            return

        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        close = bar.close.as_double()
        if action == "enter" and not is_long:
            self._enter(close)
        elif action == "exit" and is_long:
            self.close_all_positions(trade_id, reduce_only=True)

    def _advance(self, *, bar: Bar, trade: bool) -> str | None:
        close = bar.close.as_double()
        if self._prev_close is not None and self._prev_close > 0.0:
            self._returns.append(close / self._prev_close - 1.0)
        self._prev_close = close
        self._closes.append(close)

        length = int(self.config.length)
        trigger, _ = quantile_trigger_state(
            list(self._closes),
            list(self._returns),
            length=length,
            upper_quantile=float(self.config.upper_quantile),
            lower_quantile=float(self.config.lower_quantile),
        )
        if len(self._closes) < length:
            return None

        self._entry_counter = self._entry_counter + 1 if trigger else 0
        self._exit_counter = self._exit_counter + 1 if not trigger else 0
        if not trade:
            return None
        if self._entry_counter >= int(self.config.entry_confirm_bars):
            return "enter"
        if self._exit_counter >= int(self.config.exit_confirm_bars):
            return "exit"
        return None

    def _is_in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )

    def _risk_exit(self, bar: Bar) -> bool:
        """Run the percent stop and exit latch; True while the exit is still in progress."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, checked on a completed bar."""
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

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=qty,
            ),
        )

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._closes.clear()
        self._returns.clear()
        self._prev_close = None
        self._entry_counter = 0
        self._exit_counter = 0
