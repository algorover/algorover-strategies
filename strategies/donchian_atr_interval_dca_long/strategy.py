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


STRATEGY_SLUG = "donchian-atr-interval-dca-long"
# Tolerance for quantity round-down when converting position cost basis into legs.
_LEG_EPSILON = 1e-6


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            return self.value
        self.value = ((self.length - 1) * self.value + tr) / self.length
        return self.value


class _HtfDonchian:
    def __init__(self, length: int) -> None:
        self._highs: deque[float] = deque(maxlen=length)
        self._lows: deque[float] = deque(maxlen=length)
        self._closes: deque[float] = deque(maxlen=length)
        self.upper: float | None = None
        self.lower: float | None = None
        self.middle: float | None = None

    def update(self, high: float, low: float, close: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        if len(self._highs) == self._highs.maxlen:
            self.upper = max(self._highs)
            self.lower = min(self._lows)
            self.middle = sum(self._closes) / len(self._closes)

    @property
    def initialized(self) -> bool:
        return self.middle is not None


class DonchianAtrIntervalDcaLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf_bar_spec: str = "4-HOUR-LAST-EXTERNAL"
    donchian_length: PositiveInt = 20
    atr_length: PositiveInt = 20
    atr_multiplier: PositiveFloat = 2.0
    max_legs: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 30.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.01
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.375


class DonchianAtrIntervalDcaLong(Strategy):
    """4h Donchian mid minus 1h close interval DCA long with partial trims.

    FMZ index 3768 (Multi-Timeframe-Donchian-Channel-and-ATR-Dynamic-Interval-Volatility-Following-Trading-Strategy.md).
    Executable Pine: ``request.security`` 4h Donchian/SMA mid; chart ``ta.atr`` on 1h
    bars (not 4h despite comment); trade on chart close with ``interval = atr * 2``;
    init buy when ``donchian_middle - close > interval``; add when
    ``baseprice - close > interval``; trim when ``close - baseprice > interval`` then
    clear ``baseprice``. Source chart ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``; HTF
    ``240`` → ``4-HOUR``. Pine fixed 5.1 USDT slices replaced by managed ``order_fraction``.
    Review 2026-08-17: interval ATR computed on 1h trade bars to match executable Pine.

    Topology: cross-event DCA pyramid. Every init/add buy is one leg sized separately by
    the shared managed capital-fraction decision with the Runtime exposure snapshot; at
    most one order is live at a time (``_has_pending`` gates every action), so there are
    no same-event legs. Open legs are derived from the actual position cost basis
    (quantity x ``avg_px_open`` / leg budget, rounded up) and bounded by ``max_legs``
    with the static invariant ``order_fraction * max_legs <= max_total_exposure_fraction``.
    Trims sell one leg budget at the current price capped at the actual position,
    reduce-only. The added ``stop_loss_pct`` loss exit (not in the source) closes the
    whole position reduce-only when a completed 1h bar low breaches the percentage from
    the actual average entry price, then latches (cancel orders, keep closing) until flat
    with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed per-leg sizing, bounded legs,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DonchianAtrIntervalDcaLongConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("exposure envelope must not exceed 1")
        if config.order_fraction * int(config.max_legs) > config.max_total_exposure_fraction:
            raise ValueError("order_fraction * max_legs exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.htf_bar_type = _derive_bar_type(config.instrument_id, config.htf_bar_spec)
        length = int(config.donchian_length)
        self._htf = _HtfDonchian(length)
        self._ltf_atr = _WilderAtr(int(config.atr_length))
        self._base_price: float | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.htf_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.htf_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.htf_bar_type:
            self._update_htf(data)
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.htf_bar_type:
            self._update_htf(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return
        action = self._advance(bar, trade=True)
        in_position = self._position() is not None
        if self._exit_pending or (in_position and self._stop_hit(bar.low.as_double())):
            if self._latch_exit(in_position):
                return
            # Latched exit completed: the account is flat with nothing pending.
            self._base_price = None
            return
        if action is None or self._has_pending():
            return
        close = bar.close.as_double()
        kind = action
        if kind == "init_buy":
            self._buy_leg(close)
            self._base_price = close
        elif kind == "add_buy":
            self._buy_leg(close)
            self._base_price = close
        elif kind == "trim_sell":
            self._sell_slice(close)
            self._base_price = None

    def _position(self):
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return positions[0] if positions else None

    def _stop_hit(self, low: float) -> bool:
        position = self._position()
        if position is None:
            return False
        entry = float(position.avg_px_open)
        if entry <= 0.0:
            return True
        # Scaled by 100 to avoid float misses exactly at the boundary.
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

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

    def _leg_budget(self) -> float:
        c = self.config
        return float(c.initial_capital) * float(c.leverage) * float(c.order_fraction)

    def _open_legs(self) -> int:
        """Legs held, derived from the actual position cost basis (rounded up)."""
        position = self._position()
        if position is None:
            return 0
        assert self.instrument is not None
        cost = (
            position.quantity.as_double() * float(position.avg_px_open)
            * float(self.instrument.multiplier)
        )
        return math.ceil(cost / self._leg_budget() - _LEG_EPSILON)

    def _update_htf(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._htf.update(high, low, close)

    def _advance(self, bar: Bar, *, trade: bool) -> str | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        ltf_atr = self._ltf_atr.update(high, low, close)
        if not self._htf.initialized or ltf_atr is None or self._htf.middle is None:
            return None
        interval = ltf_atr * float(self.config.atr_multiplier)
        middle = float(self._htf.middle)
        if not trade:
            return None
        if self._base_price is None:
            if middle - close > interval:
                return "init_buy"
            return None
        base = self._base_price
        if base - close > interval:
            return "add_buy"
        if close - base > interval:
            return "trim_sell"
        return None

    def _buy_leg(self, price: float) -> bool:
        if self._open_legs() >= int(self.config.max_legs):
            return False
        quantity = self._slice_qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
                reduce_only=False,
            ),
        )
        return True

    def _sell_slice(self, price: float) -> bool:
        """Trim one leg budget at the current price, capped at the actual position."""
        assert self.instrument is not None
        position = self._position()
        if position is None or price <= 0.0:
            return False
        pos_qty = position.quantity.as_double()
        slice_qty = self._leg_budget() / (price * float(self.instrument.multiplier))
        sell_qty = min(pos_qty, slice_qty)
        if sell_qty <= 0.0:
            return False
        try:
            qty = self.instrument.make_qty(sell_qty, round_down=True)
        except ValueError:
            return False
        if qty.as_double() <= 0.0:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=qty,
                reduce_only=True,
            ),
        )
        return True

    def _slice_qty(self, price: float):
        """Size one DCA leg from the Runtime snapshot; never assume flat or zero reservations."""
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.htf_bar_type)

    def on_reset(self) -> None:
        length = int(self.config.donchian_length)
        self._htf = _HtfDonchian(length)
        self._ltf_atr = _WilderAtr(int(self.config.atr_length))
        self._base_price = None
        self._exit_pending = False
