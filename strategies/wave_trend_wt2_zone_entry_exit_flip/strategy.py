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


STRATEGY_SLUG = "wave-trend-wt2-zone-entry-exit-flip"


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


class WaveTrendWt2ZoneEntryExitFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    channel_length: PositiveInt = 10
    average_length: PositiveInt = 21
    signal_length: PositiveInt = 4
    overbought_level: float = 60.0
    oversold_level: float = -60.0
    use_secondary_sl: bool = True
    stop_loss_pct: PositiveFloat = 5.0
    allow_long: bool = True
    allow_short: bool = True
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 60


class WaveTrendWt2ZoneEntryExitFlip(Strategy):
    """WaveTrend wt1/wt2 cross with wt2 zone entry and exit gates.

    FMZ index 4828 (Multi-Take-Profit-and-Stop-Loss-WaveTrend-Trend-Following-
    Strategy.md). Long entry on ``crossover(wt1, wt2)`` with ``wt2 < osLevel1``;
    long exit on ``crossunder(wt1, wt2)`` with ``wt2 > obLevel1``. Short entry
    and exit are symmetric. Pine EMA HTF filter defaults off and is omitted. Source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). The
    source's optional secondary pct stop (default off) is now mandatory
    (``use_secondary_sl`` must be true): a completed bar low/high at ``stop_loss_pct`` from
    the actual average entry cancels orders and latches reduce-only closes until flat with
    nothing pending; a net position without a strategy position record is closed the same
    way. A reversal closes first and opens the new side only once flat with nothing pending.
    """

    def __init__(self, config: WaveTrendWt2ZoneEntryExitFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        if not config.use_secondary_sl:
            raise ValueError("use_secondary_sl must be true: the percent stop is the loss exit")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._esa: float | None = None
        self._d: float | None = None
        self._wt1: float | None = None
        self._wt1_history: deque[float] = deque(maxlen=int(config.signal_length))
        self._exit_pending = False
        self._deferred_entry: tuple | None = None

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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        prior = self._snapshot()
        state = self._advance(bar, trade=True)

        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if prior is None or state is None:
            return

        cross_up = crossed_over(prior["wt1"], prior["wt2"], state["wt1"], state["wt2"])
        cross_down = crossed_under(prior["wt1"], prior["wt2"], state["wt1"], state["wt2"])
        above_ob = state["wt2"] > float(self.config.overbought_level)
        below_os = state["wt2"] < float(self.config.oversold_level)
        long_exit = cross_down and above_ob
        short_exit = cross_up and below_os
        long_entry = cross_up and below_os and self.config.allow_long
        short_entry = cross_down and above_ob and self.config.allow_short

        closing = (long_exit and is_long) or (short_exit and is_short)
        side = None
        if long_entry and not is_long:
            side = OrderSide.BUY
            closing = closing or is_short
        elif short_entry and not is_short:
            side = OrderSide.SELL
            closing = closing or is_long
        if closing:
            # Close first; any new side opens only once actually flat with nothing pending.
            self._deferred_entry = (side, close) if side is not None else None
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if side is not None and not self._has_pending():
            self._enter(side, close)

    def _snapshot(self) -> dict[str, float] | None:
        if self._wt1 is None or len(self._wt1_history) < int(self.config.signal_length):
            return None
        wt2 = sum(self._wt1_history) / len(self._wt1_history)
        return {"wt1": float(self._wt1), "wt2": float(wt2)}

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float] | None:
        del trade
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        ap = (high + low + close) / 3.0
        n1 = int(self.config.channel_length)
        n2 = int(self.config.average_length)
        self._esa = ema_next(self._esa, ap, n1)
        self._d = ema_next(self._d, abs(ap - self._esa), n1) if self._esa is not None else None
        if self._esa is None or self._d is None:
            return None
        ci = wave_trend_ci(ap=ap, esa=self._esa, d=self._d)
        self._wt1 = ema_next(self._wt1, ci, n2)
        if self._wt1 is None:
            return None
        self._wt1_history.append(self._wt1)
        if len(self._wt1_history) < int(self.config.signal_length):
            return None
        wt2 = sum(self._wt1_history) / len(self._wt1_history)
        return {"wt1": float(self._wt1), "wt2": float(wt2)}

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._avg_entry()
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

    def _avg_entry(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._esa = None
        self._d = None
        self._wt1 = None
        self._wt1_history.clear()
        self._exit_pending = False
        self._deferred_entry = None
