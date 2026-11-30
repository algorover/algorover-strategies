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
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma50-bb-support-breakout-bracket"


class Sma50BbSupportBreakoutBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_length: PositiveInt = 50
    bb_length: PositiveInt = 20
    support_pct: PositiveFloat = 1.0
    stop_below_low_pct: PositiveFloat = 0.001
    take_profit_pct: PositiveFloat = 0.002
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Sma50BbSupportBreakoutBracket(Strategy):
    """SMA50 cross with lower-BB support proximity and 2:1 bracket.

    FMZ index 3638 (Trend-Tracking-Breakout-Strategy.md). Pine long on
    ``crossover(close, sma50)`` with ``close > bb_lower`` and ``low <= bb_lower*1.01``;
    ``strategy.exit`` stop ``low-5.70`` / profit ``close+11.40``. Absolute point TP/SL
    converted to ``stop_below_low_pct=0.001`` / ``take_profit_pct=0.002`` (11.4/5.7 = 2)
    of entry: stop is signal-bar low minus entry*0.1%, take-profit is entry*(1+0.2%).
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. Long-only.

    Changelog 2026-08-17: initial port; Pine 5.7/11.4 point brackets → pct defaults
    (2:1 vs entry).

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). The
    source brackets are recorded only when an entry order is actually submitted; a hit
    latches (cancel orders, keep closing reduce-only) until flat with nothing pending.
    The stop depends on the signal-bar low, so a position without recorded brackets
    (e.g. after a restart), without a strategy record, or an unexpected short is closed
    through the same latch rather than held unprotected.
    """

    def __init__(self, config: Sma50BbSupportBreakoutBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.0001 <= config.stop_below_low_pct < 1.0:
            raise ValueError("stop_below_low_pct must be a fraction between 0.0001 and 1")
        if not 0.0001 <= config.take_profit_pct < 1.0:
            raise ValueError("take_profit_pct must be a fraction between 0.0001 and 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._sma = SimpleMovingAverage(int(config.sma_length))
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._prev_close: float | None = None
        self._prev_sma: float | None = None
        self._signal_low = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        signals = self._signals(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None:
            return
        exiting = (is_long and signals["exit_long"]) or (is_short and signals["exit_short"])
        side = None
        if signals["long"] and not is_long:
            side = OrderSide.BUY
        elif signals["short"] and not is_short:
            side = OrderSide.SELL
        if exiting or (side is not None and in_position):
            # Close reduce-only first; a new side opens only once actually flat.
            if side is not None and not self._has_pending():
                self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        if side is None or self._has_pending():
            return
        self._enter(side, close)

    def _signals(self, bar: Bar) -> dict[str, bool] | None:
        long_sig = self._advance(bar, trade=True)
        if long_sig is None:
            return None
        self._signal_low = bar.low.as_double()
        return {"long": long_sig, "short": False, "exit_long": False, "exit_short": False}

    def _lower_bb(self, close: float) -> float | None:
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        basis = sum(window) / length
        var = sum((x - basis) ** 2 for x in window) / length
        dev = 2.0 * (var ** 0.5)
        return basis - dev

    def _advance(self, bar: Bar, *, trade: bool) -> bool | None:
        close = bar.close.as_double()
        low = bar.low.as_double()
        prev_close = self._prev_close
        prev_sma = self._prev_sma

        self._sma.update_raw(close)
        self._closes.append(close)
        bb_lower = self._lower_bb(close)

        long_sig = False
        if (
            trade
            and prev_close is not None
            and prev_sma is not None
            and bb_lower is not None
            and self._sma.initialized
        ):
            sma_val = float(self._sma.value)
            cross = prev_close <= prev_sma and close > sma_val
            support = low <= bb_lower * (1.0 + float(self.config.support_pct) / 100.0)
            long_sig = cross and close > bb_lower and support

        if self._sma.initialized:
            self._prev_sma = float(self._sma.value)
        self._prev_close = close
        if not self._sma.initialized or bb_lower is None:
            return None
        return long_sig if trade else None

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Source signal-bar bracket; missing bracket state or record closes the position."""
        if not is_long:
            # Long-only strategy: an unexpected short is closed, never held.
            return True
        if self._entry_price() is None or self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            # No strategy position record or no recorded bracket: exit rather than hold unprotected.
            return True
        return (
            bar.low.as_double() <= self._stop_price
            or bar.high.as_double() >= self._take_profit_price
        )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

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
        cushion = price * float(self.config.stop_below_low_pct)
        self._stop_price = self._signal_low - cushion
        self._take_profit_price = price * (1.0 + float(self.config.take_profit_pct))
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._sma.reset()
        self._closes.clear()
        self._prev_close = None
        self._prev_sma = None
        self._signal_low = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
