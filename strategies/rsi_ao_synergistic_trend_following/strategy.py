from __future__ import annotations

from collections import deque
from datetime import timedelta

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
from nautilus_trader.model.enums import OrderType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-ao-synergistic-trend-following"
_STOP_ORDER_TYPES = (OrderType.STOP_MARKET, OrderType.STOP_LIMIT)


class AwesomeOscillator:
    """Calculate the source AO as short SMA minus long SMA of bar midpoints."""

    def __init__(self, short_period: int, long_period: int) -> None:
        if short_period <= 0 or long_period <= 0:
            raise ValueError("AO periods must be positive")
        if short_period >= long_period:
            raise ValueError("AO short period must be less than long period")
        self._short_values: deque[float] = deque(maxlen=short_period)
        self._long_values: deque[float] = deque(maxlen=long_period)
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, high: float, low: float) -> None:
        midpoint = (high + low) / 2.0
        self._short_values.append(midpoint)
        self._long_values.append(midpoint)
        if len(self._long_values) == self._long_values.maxlen:
            short_sma = sum(self._short_values) / len(self._short_values)
            long_sma = sum(self._long_values) / len(self._long_values)
            self.value = short_sma - long_sma

    def reset(self) -> None:
        self._short_values.clear()
        self._long_values.clear()
        self.value = None


def source_buy_signal(*, ao: float, previous_rsi: float) -> bool:
    """Return the literal Pine buy condition using the prior bar RSI value."""
    return ao < 0.0 and previous_rsi > 50.0


def protective_levels(
    *,
    reference_price: float,
    take_profit_pct: float,
    stop_loss_pct: float,
) -> tuple[float, float]:
    """Return take-profit and stop-loss prices, in that order."""
    take_profit = reference_price * (1.0 + take_profit_pct / 100.0)
    stop_loss = reference_price * (1.0 - stop_loss_pct / 100.0)
    return take_profit, stop_loss


class RsiAoSynergisticTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable numeric defaults from FMZ 471709."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 14
    ao_short_period: PositiveInt = 5
    ao_long_period: PositiveInt = 34
    take_profit_pct: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 1.0
    warmup_days: PositiveInt = 2
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 6.1133e-05
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 7.34e-05


class RsiAoSynergisticTrendFollowingStrategy(Strategy):
    """Long-only bar strategy combining negative AO with prior-bar RSI strength.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot, replacing the fixed 1.0-unit
    quantity with ``order_fraction`` 0.000061133 of initial_capital x leverage 10 (1 HYPE at
    the 61.133 USDT median daily close of 2026-05-22 to 2026-08-20). The source OUO bracket
    becomes a market entry plus reduce-only stop-market and take-profit limit orders from
    the signal close, submitted when the position opens and cancelled when it closes.
    Restart protection: every live bar, a net long without an open or in-flight reduce-only
    stop gets its stop and target re-submitted from the cached position ``avg_px_open``; a
    short, a position without a single strategy position record, or an already crossed stop
    is closed through a reduce-only exit latch that blocks entries until flat with nothing
    pending.
    """

    def __init__(self, config: RsiAoSynergisticTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.ao_short_period >= config.ao_long_period:
            raise ValueError("AO short period must be less than long period")
        self.instrument: Instrument | None = None
        self.rsi = RelativeStrengthIndex(
            config.rsi_period,
            ma_type=MovingAverageType.WILDER,
        )
        self.ao = AwesomeOscillator(config.ao_short_period, config.ao_long_period)
        self._previous_rsi: float | None = None
        self._exit_pending = False
        self._reference_price: float | None = None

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
        allow_orders = bar.ts_event >= self.config.trade_start_ns
        if allow_orders and self._restart_guard(bar.close.as_double()):
            # Keep the indicators continuous while the exit latch completes.
            self._process_bar(bar, allow_orders=False)
            return
        self._process_bar(bar, allow_orders=allow_orders)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        previous_rsi = self._previous_rsi

        self.ao.update(high, low)
        self.rsi.update_raw(close)

        if (
            allow_orders
            and previous_rsi is not None
            and self.ao.value is not None
            and source_buy_signal(ao=self.ao.value, previous_rsi=previous_rsi)
            and not self._has_active_position_or_orders()
        ):
            self._submit_long_entry(close)

        if self.rsi.initialized:
            # Nautilus exposes normalized RSI values while Pine uses 0 through 100.
            self._previous_rsi = self.rsi.value * 100.0

    def _has_active_position_or_orders(self) -> bool:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return True
        orders = self.cache.orders_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return bool(orders)

    def _submit_long_entry(self, reference_price: float) -> None:
        """Submit one managed market entry; protective exits follow when it opens."""
        quantity = self._qty(reference_price)
        if quantity is None:
            return
        self._reference_price = reference_price
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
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

    def on_position_opened(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or event.signed_qty <= 0.0:
            return
        reference = self._reference_price or float(event.avg_px_open)
        self._reference_price = None
        self._submit_protection(event.quantity, reference)

    def on_position_closed(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            # Emulate the source OUO pair: drop the remaining protective order.
            self.cancel_all_orders(self.config.instrument_id)

    def _submit_protection(self, quantity, reference_price: float) -> None:
        """Place the source percentage exits as reduce-only venue orders."""
        assert self.instrument is not None
        take_profit, stop_loss = protective_levels(
            reference_price=reference_price,
            take_profit_pct=self.config.take_profit_pct,
            stop_loss_pct=self.config.stop_loss_pct,
        )
        try:
            take_profit_price = self.instrument.make_price(take_profit)
            stop_loss_price = self.instrument.make_price(stop_loss)
        except ValueError:
            self.log.warning("Protective exit prices violate instrument precision")
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self.submit_order(
            self.order_factory.stop_market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=quantity,
                trigger_price=stop_loss_price,
                reduce_only=True,
            ),
        )
        self.submit_order(
            self.order_factory.limit(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=quantity,
                price=take_profit_price,
                post_only=False,
                reduce_only=True,
            ),
        )

    def _restart_guard(self, close: float) -> bool:
        """Re-create a lost reduce-only stop after a restart; True while the exit latch runs.

        Orders pending acceptance count as present, so an in-flight stop is never duplicated.
        """
        instrument_id = self.config.instrument_id
        if self._exit_pending:
            return self._latch_exit()
        is_long = self.portfolio.is_net_long(instrument_id)
        if not (is_long or self.portfolio.is_net_short(instrument_id)):
            return False
        if self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id):
            return False
        open_orders = self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        if any(o.is_reduce_only and o.order_type in _STOP_ORDER_TYPES for o in open_orders):
            return False
        positions = self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
        entry = float(positions[0].avg_px_open) if len(positions) == 1 else 0.0
        if not is_long or entry <= 0.0:
            # Long-only strategy: a short or unrecorded net position is closed, never held.
            return self._latch_exit()
        stop = entry * (100.0 - float(self.config.stop_loss_pct)) / 100.0
        if close <= stop:
            return self._latch_exit()
        for order in open_orders:
            if order.is_reduce_only:
                self.cancel_order(order)
        self._submit_protection(positions[0].quantity, entry)
        return False

    def _latch_exit(self) -> bool:
        """Cancel orders and close reduce-only until flat with nothing pending."""
        instrument_id = self.config.instrument_id
        self._exit_pending = True
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self.cache.orders_open(
            instrument_id=instrument_id, strategy_id=self.id,
        ) or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id):
            return True
        self._exit_pending = False
        return False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._reference_price = None
        self.rsi.reset()
        self.ao.reset()
        self._previous_rsi = None
