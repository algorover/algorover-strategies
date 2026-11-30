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


STRATEGY_SLUG = "pivot-pop-atr-reversal-stop"


class WilderAtr:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._seed: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        if self._prev_close is None:
            self._prev_close = close
            return None
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._seed.append(tr)
            if len(self._seed) < self.length:
                return None
            self.value = sum(self._seed) / self.length
            self._seed.clear()
            return self.value
        self.value = ((self.length - 1) * self.value + tr) / self.length
        return self.value

    def reset(self) -> None:
        self.value = None
        self._prev_close = None
        self._seed.clear()


class PivotPopAtrReversalStopConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    pivot_left: PositiveInt = 4
    pivot_right: PositiveInt = 2
    atr_length: PositiveInt = 14
    atr_mult: PositiveFloat = 0.1
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class PivotPopAtrReversalStop(Strategy):
    """Pivot-of-pivot ATR-filtered reversal stop-breakout long and short.

    FMZ index 3470 (Pivot-Reversal-Quantitative-Strategy-Based-on-Pivot-Points.md).
    ``pivotHighSig/pivotLowSig`` with ATR tolerance arms ``le/se``; entries are buy/sell
    stops at pivot-of-pivot levels ``pphprice/pplprice`` plus one tick. Differs from
    ``pivot_reversal_stop`` (3431: basic pivots, no ATR/pop) and ``pivot_lsma_reversal_long``
    (3468: LSMA filter, long-only, pivot-low close). Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.

    Changelog:
    - 2026-08-14: Use independent long/short entry branches like Pine instead of
      ``elif`` so both stop triggers can be evaluated on the same bar.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). A signal against an open position closes reduce-only first;
    the entry opens only in ``on_position_closed`` once flat with nothing pending. Both
    triggers on one bar keep the source's net result without the round trip: an open
    position reverses and a flat account stays flat. The source has no loss exit, so
    ``stop_loss_pct`` closes when a completed bar breaches that distance from the actual
    average entry (also after a restart); a net position without a strategy position
    record is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: PivotPopAtrReversalStopConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        left = int(config.pivot_left)
        right = int(config.pivot_right)
        self._left = left
        self._right = right
        self._window = left + right + 1
        self._highs: deque[float] = deque(maxlen=self._window)
        self._lows: deque[float] = deque(maxlen=self._window)
        self._atr = WilderAtr(int(config.atr_length))
        self._hprice = 0.0
        self._lprice = 0.0
        self._le = False
        self._se = False
        self._ph1 = 0.0
        self._ph2 = 0.0
        self._ph3 = 0.0
        self._pl1 = 0.0
        self._pl2 = 0.0
        self._pl3 = 0.0
        self._pphprice = 0.0
        self._pplprice = 0.0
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
        long_sig, short_sig = self._advance(bar, trade=True)

        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return
        close = bar.close.as_double()
        side = None
        if long_sig and short_sig:
            # Source net result of both stop triggers: reverse an open position, flat stays flat.
            side = OrderSide.SELL if is_long else OrderSide.BUY if is_short else None
        elif long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if is_long or is_short:
            # Close first; the entry opens only once the account is flat.
            self._flip(side, close)
        else:
            self._enter(side, close)

    def _pivot_high_sig(self, highs: list[float], atr_val: float) -> float | None:
        center = self._left
        candidate = highs[center]
        mult = float(self.config.atr_mult)
        for i in range(1, self._left + 1):
            if candidate < highs[center - i] + atr_val * mult:
                return None
        for i in range(self._right):
            newer = len(highs) - 1 - i
            if candidate < highs[newer] + atr_val * mult:
                return None
        return candidate

    def _pivot_low_sig(self, lows: list[float], atr_val: float) -> float | None:
        center = self._left
        candidate = lows[center]
        mult = float(self.config.atr_mult)
        for i in range(1, self._left + 1):
            if candidate > lows[center - i] - atr_val * mult:
                return None
        for i in range(self._right):
            newer = len(lows) - 1 - i
            if candidate > lows[newer] - atr_val * mult:
                return None
        return candidate

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        self._highs.append(high)
        self._lows.append(low)
        atr_val = self._atr.update(high, low, close)

        swh: float | None = None
        swl: float | None = None
        if atr_val is not None and len(self._highs) >= self._window:
            swh = self._pivot_high_sig(list(self._highs), atr_val)
            swl = self._pivot_low_sig(list(self._lows), atr_val)

        swh_cond = swh is not None
        swl_cond = swl is not None

        if swh_cond:
            self._hprice = swh
            self._le = True
        elif self._le and high > self._hprice:
            self._le = False

        if swl_cond:
            self._lprice = swl
            self._se = True
        elif self._se and low < self._lprice:
            self._se = False

        if swh_cond:
            self._ph3 = self._ph2
            self._ph2 = self._ph1
            self._ph1 = self._hprice
            if self._ph2 > self._ph1 and self._ph2 > self._ph3:
                self._pphprice = self._ph2
        if swl_cond:
            self._pl3 = self._pl2
            self._pl2 = self._pl1
            self._pl1 = self._lprice
            if self._pl2 < self._pl1 and self._pl2 < self._pl3:
                self._pplprice = self._pl2

        if not trade:
            return False, False

        tick = self.instrument.price_increment.as_double() if self.instrument else 0.0
        long_sig = (
            self._le
            and self._pphprice > 0.0
            and high >= self._pphprice + tick
        )
        short_sig = (
            self._se
            and self._pplprice > 0.0
            and low <= self._pplprice - tick
        )
        return long_sig, short_sig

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

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the open position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._atr.reset()
        self._hprice = self._lprice = 0.0
        self._le = self._se = False
        self._ph1 = self._ph2 = self._ph3 = 0.0
        self._pl1 = self._pl2 = self._pl3 = 0.0
        self._pphprice = self._pplprice = 0.0
        self._exit_pending = False
        self._deferred_entry = None
