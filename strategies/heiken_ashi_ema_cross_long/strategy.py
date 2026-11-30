from __future__ import annotations

from dataclasses import dataclass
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


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


@dataclass(frozen=True)
class _HaBar:
    open: float
    high: float
    low: float
    close: float


STRATEGY_SLUG = "heiken-ashi-ema-cross-long"


class HeikenAshiEmaCrossLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ma_length: PositiveInt = 50
    slow_ma_length: PositiveInt = 100
    stop_loss_pct: PositiveFloat = 0.075
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class HeikenAshiEmaCrossLong(Strategy):
    """Heikin-Ashi smoothed EMA open/close cross long-only with percent stop.

    FMZ index 3500 (Cryptocurrency-Trend-Following-Strategy-Based-on-Heiken-Ashi.md).
    Executable Pine (``onlylong=true``): EMA(50) on OHLC, Heikin-Ashi transform of
    those EMA series, then EMA(100) on HA open/close; long when ``o2 < c2`` crosses
    from ``o2[1] > c2[1]``, ``strategy.close`` on opposite cross. Heikin Ashi is
    computed from ordinary OHLC bars in-strategy (no HA bar type). Pine ``security``
    on the HA ticker is approximated by applying HA recursion to EMA-smoothed OHLC.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. ``stop_loss_pct`` mirrors Pine
    ``sl=0.075``. Managed ``order_fraction`` replaces percent-of-equity sizing.
    Review 2026-08-14: signal close before ``_has_pending()`` gate.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; one long position, no adds. The source percent stop is
    kept (armed from the signal close only when an entry is submitted); an open position
    with no armed stop (for example after a restart) rebuilds it from the actual average
    entry price, and a net position without a strategy position record is closed. Stop
    exits latch (cancel open orders, keep closing reduce-only) until flat with nothing
    pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop rebuild after
    restart and exit latch.
    """

    def __init__(self, config: HeikenAshiEmaCrossLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct is a fraction: at least 0.001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_o: float | None = None
        self._ema_c: float | None = None
        self._ema_h: float | None = None
        self._ema_l: float | None = None
        self._ha_prev_o: float | None = None
        self._ha_prev_c: float | None = None
        self._o2: float | None = None
        self._c2: float | None = None
        self._prev_o2: float | None = None
        self._prev_c2: float | None = None
        self._stop_price = 0.0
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
        # Indicator state advances every bar regardless of the exit path.
        state = self._advance(bar, trade=True)
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        in_position = is_long or self.portfolio.is_net_short(iid)
        low = bar.low.as_double()
        close = bar.close.as_double()

        stop_hit = in_position and not is_long  # long-only: an unexpected short is closed
        if is_long and self._stop_price <= 0.0 and not self._exit_pending:
            self._stop_price = self._rebuild_stop()
            stop_hit = self._stop_price <= 0.0
        if is_long and self._stop_price > 0.0 and low <= self._stop_price:
            stop_hit = True
        if self._exit_pending or stop_hit:
            self._stop_price = 0.0
            if self._latch_exit(in_position):
                return
            is_long = in_position = False

        if state is None:
            return
        buy = state["o2"] < state["c2"] and state["prev_o2"] > state["prev_c2"]
        sell = state["o2"] > state["c2"] and state["prev_o2"] < state["prev_c2"]

        if sell and is_long:
            # The pending close blocks entries on this bar, as in the source.
            self.close_all_positions(iid, reduce_only=True)
            self._stop_price = 0.0
            return

        if self._has_pending():
            return

        if buy and not in_position and self._enter(close):
            self._stop_price = close * (1.0 - float(self.config.stop_loss_pct))

    def _rebuild_stop(self) -> float:
        """Stop from the actual average entry; 0 when no strategy position record exists."""
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        if not positions:
            return 0.0
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return 0.0
        return entry * (1.0 - float(self.config.stop_loss_pct))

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

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        fast = int(self.config.fast_ma_length)
        slow = int(self.config.slow_ma_length)

        self._ema_o = ema_next(self._ema_o, open_, fast)
        self._ema_c = ema_next(self._ema_c, close, fast)
        self._ema_h = ema_next(self._ema_h, high, fast)
        self._ema_l = ema_next(self._ema_l, low, fast)
        if None in (self._ema_o, self._ema_c, self._ema_h, self._ema_l):
            return None

        ha = self._heikin_ashi(self._ema_o, self._ema_h, self._ema_l, self._ema_c)
        prev_o2 = self._o2
        prev_c2 = self._c2
        self._o2 = ema_next(self._o2, ha.open, slow)
        self._c2 = ema_next(self._c2, ha.close, slow)
        if prev_o2 is None or prev_c2 is None or self._o2 is None or self._c2 is None:
            return None
        return {
            "o2": self._o2,
            "c2": self._c2,
            "prev_o2": prev_o2,
            "prev_c2": prev_c2,
        }

    def _heikin_ashi(self, o: float, h: float, l: float, c: float) -> _HaBar:
        ha_close = (o + h + l + c) / 4.0
        if self._ha_prev_o is None or self._ha_prev_c is None:
            ha_open = (o + c) / 2.0
        else:
            ha_open = (self._ha_prev_o + self._ha_prev_c) / 2.0
        ha_high = max(h, ha_open, ha_close)
        ha_low = min(l, ha_open, ha_close)
        self._ha_prev_o = ha_open
        self._ha_prev_c = ha_close
        return _HaBar(open=ha_open, high=ha_high, low=ha_low, close=ha_close)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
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
                strategy_size_multiplier=strategy_size_multiplier,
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
        self._ema_o = None
        self._ema_c = None
        self._ema_h = None
        self._ema_l = None
        self._ha_prev_o = None
        self._ha_prev_c = None
        self._o2 = None
        self._c2 = None
        self._prev_o2 = None
        self._prev_c2 = None
        self._stop_price = 0.0
