from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _WilderRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value = 0.0
        self._pending: list[float] = []
        self._ready = False

    def update(self, src: float) -> float | None:
        if not self._ready:
            self._pending.append(src)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            self._ready = True
            return self.value
        self.value = ((self.length - 1) * self.value + src) / self.length
        return self.value

    def reset(self) -> None:
        self.value = 0.0
        self._pending.clear()
        self._ready = False


class _Rmi:
    def __init__(self, length: int, momentum: int, *, zero_check_up: _WilderRma | None = None) -> None:
        self.length = length
        self.momentum = momentum
        self._up = _WilderRma(length)
        self._down = _WilderRma(length)
        self._zero_check_up = zero_check_up
        self._srcs: deque[float] = deque(maxlen=momentum + 2)
        self.value: float | None = None

    def update(self, src: float) -> float | None:
        self._srcs.append(src)
        if len(self._srcs) <= self.momentum:
            return None
        change = src - self._srcs[-1 - self.momentum]
        up = self._up.update(max(change, 0.0))
        down = self._down.update(-min(change, 0.0))
        if up is None or down is None:
            return None
        zero_up = self._zero_check_up.value if self._zero_check_up and self._zero_check_up._ready else up
        if down == 0.0:
            self.value = 100.0
        elif zero_up == 0.0:
            self.value = 0.0
        else:
            self.value = 100.0 - 100.0 / (1.0 + up / down)
        return self.value

    def reset(self) -> None:
        self._up.reset()
        self._down.reset()
        self._srcs.clear()
        self.value = None


class _ChandeMo:
    def __init__(self, length: int) -> None:
        self.length = length
        self._prev: float | None = None
        self._gains: deque[float] = deque(maxlen=length)
        self._losses: deque[float] = deque(maxlen=length)
        self.value: float | None = None
        self.prev_value: float | None = None

    def update(self, src: float) -> float | None:
        if self._prev is None:
            self._prev = src
            return None
        change = src - self._prev
        self._prev = src
        self._gains.append(max(change, 0.0))
        self._losses.append(-min(change, 0.0))
        if len(self._gains) < self.length:
            return None
        sm1 = sum(self._gains)
        sm2 = sum(self._losses)
        denom = sm1 + sm2
        self.prev_value = self.value
        self.value = 50.0 if denom == 0.0 else 100.0 * (sm1 - sm2) / denom + 50.0
        return self.value

    def reset(self) -> None:
        self._prev = None
        self._gains.clear()
        self._losses.clear()
        self.value = self.prev_value = None


STRATEGY_SLUG = "super-momentum-rmi-cmo-flip"


class SuperMomentumRmiCmoFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    cmo_length: PositiveInt = 9
    chande_buy: PositiveFloat = 25.0
    chande_sell: PositiveFloat = 75.0
    rmi1_length: PositiveInt = 8
    rmi1_momentum: PositiveInt = 3
    rmi1_buy: PositiveFloat = 37.0
    rmi1_sell: PositiveFloat = 57.0
    rmi2_length: PositiveInt = 12
    rmi2_momentum: PositiveInt = 3
    rmi2_buy: PositiveFloat = 37.0
    rmi2_sell: PositiveFloat = 72.0
    rmi3_length: PositiveInt = 30
    rmi3_momentum: PositiveInt = 53
    rmi3_buy: PositiveFloat = 24.0
    rmi3_sell: PositiveFloat = 46.0
    rmi4_length: PositiveInt = 520
    rmi4_momentum: PositiveInt = 137
    rmi4_buy: PositiveFloat = 100.0
    rmi4_sell: float = 0.0
    rmi5_length: PositiveInt = 520
    rmi5_momentum: PositiveInt = 137
    rmi5_buy: float = 0.0
    rmi5_sell: PositiveFloat = 47.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class SuperMomentumRmiCmoFlip(Strategy):
    """Five RMI plus Chande MO conjunction flip.

    FMZ index 5327 (超级动量策略Super-Momentum-Strategy.md). Long when RMI5
    above buy line, RMI1-4 below buy lines, and Chande MO crosses above buy
    line; mirrored short bundle on sell lines. Pine RMI2 momentum/zero-check
    and RMI5 zero-check typos preserved. Source ``period: 3m`` →
    ``3-MINUTE-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. The added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a signal bar breaches the percentage from the actual average
    entry price, then latches (cancel open orders, keep closing) until flat with nothing
    pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: SuperMomentumRmiCmoFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._chande = _ChandeMo(int(config.cmo_length))
        self._rmi1 = _Rmi(int(config.rmi1_length), int(config.rmi1_momentum))
        self._rmi2 = _Rmi(
            int(config.rmi2_length),
            int(config.rmi1_momentum),
            zero_check_up=self._rmi1._up,
        )
        self._rmi3 = _Rmi(int(config.rmi3_length), int(config.rmi3_momentum))
        self._rmi4 = _Rmi(int(config.rmi4_length), int(config.rmi4_momentum))
        self._rmi5 = _Rmi(
            int(config.rmi5_length),
            int(config.rmi5_momentum),
            zero_check_up=self._rmi4._up,
        )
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
        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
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
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        # Source if/elif: the long bundle has precedence.
        if long_sig:
            side = OrderSide.BUY
        elif short_sig:
            side = OrderSide.SELL
        else:
            return
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        close = bar.close.as_double()
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill, compared scaled by 100."""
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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        cmo = self._chande.update(close)
        r1 = self._rmi1.update(close)
        r2 = self._rmi2.update(close)
        r3 = self._rmi3.update(close)
        r4 = self._rmi4.update(close)
        r5 = self._rmi5.update(close)
        if None in (cmo, r1, r2, r3, r4, r5):
            return None
        assert self._chande.prev_value is not None
        long_cmo = crossed_over(
            self._chande.prev_value,
            float(self.config.chande_buy),
            cmo,
            float(self.config.chande_buy),
        )
        short_cmo = crossed_under(
            self._chande.prev_value,
            float(self.config.chande_sell),
            cmo,
            float(self.config.chande_sell),
        )
        long_sig = (
            r5 > float(self.config.rmi5_buy)
            and r4 < float(self.config.rmi4_buy)
            and r3 < float(self.config.rmi3_buy)
            and r2 < float(self.config.rmi2_buy)
            and r1 < float(self.config.rmi1_buy)
            and long_cmo
        )
        short_sig = (
            r5 < float(self.config.rmi5_sell)
            and r4 > float(self.config.rmi4_sell)
            and r3 > float(self.config.rmi3_sell)
            and r2 > float(self.config.rmi2_sell)
            and r1 > float(self.config.rmi1_sell)
            and short_cmo
        )
        if not trade:
            return long_sig, short_sig
        return long_sig, short_sig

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
        self._chande.reset()
        for rmi in (self._rmi1, self._rmi2, self._rmi3, self._rmi4, self._rmi5):
            rmi.reset()
