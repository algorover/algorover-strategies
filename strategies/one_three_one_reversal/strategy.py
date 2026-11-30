from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.contingent_orders import contingent_orders
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import OrderType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "one-three-one-reversal"


def reversal_levels(
    opens: tuple[float, float, float, float],
    closes: tuple[float, float, float, float],
    lows: tuple[float, float, float, float],
    *,
    risk_reward_ratio: float,
) -> tuple[float, float] | None:
    """Calculate stop-loss and take-profit prices for the original candle pattern."""
    red_candle = (
        closes[0] < opens[0]
        and lows[0] < lows[1]
        and lows[0] < lows[2]
        and lows[0] < lows[3]
    )
    green_candles = all(closes[index] > opens[index] for index in (1, 2, 3))
    higher_closes = closes[3] > closes[2] > closes[1]
    if not red_candle or not green_candles or not higher_closes:
        return None

    stop_loss = lows[0]
    take_profit = closes[3] + (closes[3] - stop_loss) * risk_reward_ratio
    return stop_loss, take_profit


class OneThreeOneReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the one-red-three-green candle reversal strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-HOUR-LAST-INTERNAL"
    risk_reward_ratio: PositiveFloat = 1.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class OneThreeOneReversal(Strategy):
    """Faithful migration of FMZ 430364 with fixed bracket exits.

    Strategy Refactor V3: the long bracket entry goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``); the stop and target children are reduce-only.
    The signal-candle stop cannot be rebuilt from a preset distance, so a position found
    without a live protective stop order (e.g. after a restart), or an unexpected short,
    is closed through a persistent exit latch that cancels open orders and keeps closing
    reduce-only until flat with nothing pending; no entry happens on that path.
    """

    def __init__(self, config: OneThreeOneReversalConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")

        self.instrument: Instrument | None = None
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta == requested.spec.timedelta:
            self.signal_bar_type = config.bar_type
            self.composite_bar_type = None
        else:
            self.signal_bar_type = requested
            source_spec = str(config.bar_type).removeprefix(f"{config.instrument_id}-")
            source_prefix, _, source_origin = source_spec.rsplit("-", 2)
            self.composite_bar_type = BarType.from_str(
                f"{self.signal_bar_type}@{source_prefix}-{source_origin}",
            )
        self.bars: deque[Bar] = deque(maxlen=4)
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        if self.composite_bar_type is None:
            self.request_bars(self.signal_bar_type, start=start)
            self.subscribe_bars(self.signal_bar_type)
        else:
            self.request_aggregated_bars([self.composite_bar_type], start=start)
            self.subscribe_bars(self.composite_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self.bars.append(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        self.bars.append(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        # Long-only: an unexpected short or a long without a live stop is closed, not held.
        unprotected = is_short or (is_long and not self._has_protective_stop())
        if self._exit_pending or unprotected:
            if self._latch_exit(in_position):
                return
        if len(self.bars) < 4 or self._has_orders_or_position():
            return

        opens = tuple(item.open.as_double() for item in self.bars)
        closes = tuple(item.close.as_double() for item in self.bars)
        lows = tuple(item.low.as_double() for item in self.bars)
        levels = reversal_levels(
            opens,  # type: ignore[arg-type]
            closes,  # type: ignore[arg-type]
            lows,  # type: ignore[arg-type]
            risk_reward_ratio=self.config.risk_reward_ratio,
        )
        if levels is None:
            return

        stop_loss, take_profit = levels
        self._enter_with_bracket(bar.close.as_double(), stop_loss, take_profit)

    def _has_orders_or_position(self) -> bool:
        return bool(
            self.portfolio.is_net_long(self.config.instrument_id)
            or self.portfolio.is_net_short(self.config.instrument_id)
            or self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _has_protective_stop(self) -> bool:
        """Return whether a live stop order still protects the strategy position."""
        orders = self.cache.orders(instrument_id=self.config.instrument_id, strategy_id=self.id)
        return any(
            order.order_type == OrderType.STOP_MARKET and not order.is_closed for order in orders
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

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

    def _enter_with_bracket(self, close: float, stop_loss: float, take_profit: float) -> None:
        assert self.instrument is not None
        quantity = self._position_quantity(close)
        if quantity is None:
            return

        # Submit the market entry with OCO exits to preserve PineScript intrabar behavior.
        order_list = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
            entry_order_type=OrderType.MARKET,
            tp_order_type=OrderType.LIMIT,
            tp_price=self.instrument.make_price(take_profit),
            tp_post_only=False,
            sl_order_type=OrderType.STOP_MARKET,
            sl_trigger_price=self.instrument.make_price(stop_loss),
        )

    def _position_quantity(self, price: float):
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
        self.unsubscribe_bars(self.composite_bar_type or self.signal_bar_type)

    def on_reset(self) -> None:
        self.bars.clear()
        self._exit_pending = False
