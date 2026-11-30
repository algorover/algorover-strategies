from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt
from typing import Literal

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-bollinger-bands-fusion-ltc"


PositionSide = Literal[-1, 0, 1]


def bollinger_bands(values: deque[float], multiplier: float) -> tuple[float, float, float]:
    """Return the population-deviation basis, upper band, and lower band."""
    basis = sum(values) / len(values)
    variance = sum((value - basis) ** 2 for value in values) / len(values)
    deviation = multiplier * sqrt(variance)
    return basis, basis + deviation, basis - deviation


def source_entry_signal(
    *,
    previous_rsi: float,
    rsi: float,
    previous_close: float,
    close: float,
    previous_lower: float,
    lower: float,
    previous_upper: float,
    upper: float,
    oversold: float,
    overbought: float,
) -> PositionSide:
    """Return 1 for the source long entry, -1 for short, or 0 for no entry."""
    rsi_crossed_up = previous_rsi <= oversold and rsi > oversold
    lower_crossed_up = previous_close <= previous_lower and close > lower
    if rsi_crossed_up and lower_crossed_up:
        return 1

    rsi_crossed_down = previous_rsi >= overbought and rsi < overbought
    upper_crossed_down = previous_close >= previous_upper and close < upper
    if rsi_crossed_down and upper_crossed_down:
        return -1
    return 0


class RsiBollingerBandsFusionLtcConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable numeric defaults from FMZ 441147."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 5
    oversold: PositiveFloat = 20.0
    overbought: PositiveFloat = 80.0
    bollinger_length: PositiveInt = 60
    bollinger_multiplier: PositiveFloat = 2.0
    warmup_days: PositiveInt = 1
    trade_start_ns: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.001860175
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00223221


class RsiBollingerBandsFusionLtcStrategy(Strategy):
    """Bar strategy preserving the source RSI and Bollinger crossover entries.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the fixed
    one-unit ``quantity``); entries wait while orders are pending. An opposite signal
    closes reduce-only first and opens the new side only in ``on_position_closed`` once
    flat with nothing pending (the port reversed with one netting order). The source has no
    loss exit, so ``stop_loss_pct`` closes when a completed bar breaches that distance from
    the actual average entry (also after a restart); a net position without a strategy
    position record is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: RsiBollingerBandsFusionLtcConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.rsi = RelativeStrengthIndex(config.rsi_length, ma_type=MovingAverageType.WILDER)
        self._opens: deque[float] = deque(maxlen=config.bollinger_length)
        self._previous_rsi: float | None = None
        self._previous_close: float | None = None
        self._previous_upper: float | None = None
        self._previous_lower: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        open_price = bar.open.as_double()
        close = bar.close.as_double()
        self.rsi.update_raw(open_price)
        self._opens.append(open_price)

        if len(self._opens) != self.config.bollinger_length or not self.rsi.initialized:
            return

        _, upper, lower = bollinger_bands(self._opens, self.config.bollinger_multiplier)
        rsi = self.rsi.value * 100.0
        if allow_orders and self._risk_exit_in_progress(bar):
            allow_orders = False
        if (
            allow_orders
            and self._previous_rsi is not None
            and self._previous_close is not None
            and self._previous_upper is not None
            and self._previous_lower is not None
        ):
            target = source_entry_signal(
                previous_rsi=self._previous_rsi,
                rsi=rsi,
                previous_close=self._previous_close,
                close=close,
                previous_lower=self._previous_lower,
                lower=lower,
                previous_upper=self._previous_upper,
                upper=upper,
                oversold=self.config.oversold,
                overbought=self.config.overbought,
            )
            if target != 0:
                # Pine's stop is already marketable after either crossover signal.
                self._submit_market_target(target, close)

        self._previous_rsi = rsi
        self._previous_close = close
        self._previous_upper = upper
        self._previous_lower = lower

    def _current_side(self) -> PositionSide:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _risk_exit_in_progress(self, bar: Bar) -> bool:
        """Run the percent stop and exit latch; True while no entry may be placed."""
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        side = self._current_side()
        risk_hit = side != 0 and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=side == 1,
        )
        if self._exit_pending or risk_hit:
            return self._latch_exit(side != 0)
        return False

    def _submit_market_target(self, target: PositionSide, close: float) -> None:
        """Open when flat, or close first to reverse, preserving Pine's no-pyramiding default."""
        current = self._current_side()
        if target == current or self._has_pending():
            return
        side = OrderSide.BUY if target == 1 else OrderSide.SELL
        if current == 0:
            self._enter(side, close)
        else:
            self._flip(side, close)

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

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, checked on completed bars."""
        entry = self._average_entry()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.rsi.reset()
        self._opens.clear()
        self._previous_rsi = None
        self._previous_close = None
        self._previous_upper = None
        self._previous_lower = None
        self._exit_pending = False
        self._deferred_entry = None
