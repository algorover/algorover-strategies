"""FMZ Key Reversal Up strategy evaluated on completed hourly bars."""

from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Sequence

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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "key-reversal-up-backtest"
MIN_PRICE_OFFSET = 1e-6


def key_reversal_up_signal(
    *,
    lows: Sequence[float],
    closes: Sequence[float],
    lookback_bars: int,
) -> bool:
    """Return whether the latest bar matches the source long signal.

    The comparison window ends on the preceding bar, matching
    ``lowest(low[1], nLength)`` in the PineScript source.
    """
    required = lookback_bars + 1
    if len(lows) < required or len(closes) < 2:
        return False
    previous_lows = lows[-required:-1]
    return lows[-1] < min(previous_lows) and closes[-1] > closes[-2]


def exit_threshold_hit(
    *,
    high: float,
    low: float,
    entry_anchor: float,
    take_profit_pips: float,
    stop_loss_pips: float,
) -> bool:
    """Return whether either source price-unit exit threshold was touched."""
    stop_hit = low <= entry_anchor - stop_loss_pips
    take_profit_hit = high >= entry_anchor + take_profit_pips
    return stop_hit or take_profit_hit


class KeyReversalUpBacktestStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable FMZ defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    lookback_bars: PositiveInt = 1
    take_profit_pips: PositiveFloat = 20.0
    stop_loss_pips: PositiveFloat = 10.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class KeyReversalUpBacktestStrategy(Strategy):
    """Hold a long position while the source anchor remains active.

    A new key-reversal signal resets the anchor to that bar's close. The source
    calls its single long entry on every active bar, but PineScript's default
    pyramiding setting keeps only one position, so this implementation submits
    an order only while flat. Stop-loss and take-profit values remain absolute
    price offsets despite their original ``pip`` labels.

    Managed runtime contract: the single opening is sized by the shared
    capital-fraction decision against the Runtime exposure snapshot (legacy
    ``notional_fraction`` 1.0 = ``leverage x order_fraction``). Once the anchor is
    cleared the close latches (cancel open orders, keep closing reduce-only) until
    the position is actually flat with nothing pending; after a restart the anchor is
    unknown, so an open position is closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and exit latch.
    """

    def __init__(self, config: KeyReversalUpBacktestStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_loss_pips < MIN_PRICE_OFFSET or config.take_profit_pips < MIN_PRICE_OFFSET:
            raise ValueError("stop_loss_pips and take_profit_pips must be >= 1e-6")
        self.instrument: Instrument | None = None
        self._bars: deque[Bar] = deque(maxlen=config.lookback_bars + 1)
        self._entry_anchor: float | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._bars.append(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        self._bars.append(bar)
        if self._exit_pending and self._latch_exit():
            return
        if self._has_active_orders():
            return

        lows = [item.low.as_double() for item in self._bars]
        closes = [item.close.as_double() for item in self._bars]
        signal = key_reversal_up_signal(
            lows=lows,
            closes=closes,
            lookback_bars=self.config.lookback_bars,
        )
        if signal:
            self._entry_anchor = closes[-1]
            if not self.portfolio.is_net_long(self.config.instrument_id):
                self._enter(closes[-1])

        if self._entry_anchor is None:
            if self.portfolio.is_net_long(self.config.instrument_id):
                # Anchor inactive (exit threshold hit on the prior bar, or unknown after
                # a restart): close reduce-only and latch until actually flat.
                self._latch_exit()
            return

        if exit_threshold_hit(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            entry_anchor=self._entry_anchor,
            take_profit_pips=self.config.take_profit_pips,
            stop_loss_pips=self.config.stop_loss_pips,
        ):
            # PineScript clears the anchor after evaluating the active state;
            # the next bar observes the inactive state and submits the close.
            self._entry_anchor = None

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if self.portfolio.is_net_long(self.config.instrument_id) or self.portfolio.is_net_short(
            self.config.instrument_id,
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_active_orders():
            return True
        self._exit_pending = False
        return False

    def _has_active_orders(self) -> bool:
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(self.config.instrument_id, OrderSide.BUY, quantity)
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._bars.clear()
        self._entry_anchor = None
        self._exit_pending = False
