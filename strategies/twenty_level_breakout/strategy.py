from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from math import ceil
from math import floor

from algorover_backtest_core.contingent_orders import contingent_orders
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import OrderType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class BreakoutOrder:
    """Source signal side and absolute entry, take-profit, and stop-loss prices."""

    side: str
    entry: float
    take_profit: float
    stop_loss: float


def source_breakout_order(
    close: float,
    *,
    rsi: float,
    ema: float,
    rsi_threshold: float = 40.0,
) -> BreakoutOrder | None:
    """Reproduce the source's inverted order conditions using a two-decimal base price.

    Source variable ``isLong`` submits Short and ``isShort`` submits Long; this
    counterintuitive mapping is preserved. The original Long branch is unreachable
    because close cannot be below base after flooring.
    """
    if close <= 0.0:
        raise ValueError("close must be positive")
    base = floor(close * 100.0) / 100.0
    eighty_level = base - 0.002
    twenty_level = base + 0.002
    is_long = (
        close > twenty_level
        and close > base
        and close <= base + 0.01
        and rsi > rsi_threshold
        and ema < close
    )
    is_short = close < eighty_level and close < base and close >= base - 0.01
    if is_long:
        return BreakoutOrder("SELL", twenty_level, base - 0.01, base + 0.02)
    if is_short:
        return BreakoutOrder("BUY", eighty_level, base + 0.015, base - 0.02)
    return None


def tick_aligned_exit_prices(
    setup: BreakoutOrder,
    *,
    reference_price: float,
    tick_size: float,
) -> tuple[float, float]:
    """Round outward by exchange tick and return executable take-profit and stop prices."""
    if tick_size <= 0.0:
        raise ValueError("tick_size must be positive")
    if setup.side == "SELL":
        take_profit = floor(setup.take_profit / tick_size) * tick_size
        stop_loss = ceil(setup.stop_loss / tick_size) * tick_size
        if take_profit >= reference_price:
            take_profit = floor(reference_price / tick_size - 1.0) * tick_size
        if stop_loss <= reference_price:
            stop_loss = ceil(reference_price / tick_size + 1.0) * tick_size
    else:
        take_profit = ceil(setup.take_profit / tick_size) * tick_size
        stop_loss = floor(setup.stop_loss / tick_size) * tick_size
        if take_profit <= reference_price:
            take_profit = ceil(reference_price / tick_size + 1.0) * tick_size
        if stop_loss >= reference_price:
            stop_loss = floor(reference_price / tick_size - 1.0) * tick_size
    return take_profit, stop_loss


STRATEGY_SLUG = "twenty-level-breakout"


class TwentyLevelBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 442868 configuration; searchable parameters come from explicit source values."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 14
    ema_period: PositiveInt = 50
    rsi_threshold: PositiveFloat = 40.0
    warmup_days: PositiveInt = 5
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.000075065
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0000901
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class TwentyLevelBreakout(Strategy):
    """Migration preserving inverted names, short-only behavior, and absolute-price exits.

    Strategy Refactor V3 (2026-09-26): the bracket entry goes only through the shared
    managed capital-fraction decision with the Runtime exposure snapshot. The source fixed
    quantity of 1 SOL maps to ``order_fraction`` = 1 x 75.065 (SOLUSDT 1d median close
    2026-05-22..2026-08-20) / (100000 x 10). The source bracket stop-market and take-profit
    are reduce-only resting orders. A position without a working reduce-only stop order
    (for example after a restart that lost the bracket, or a rejected stop) is closed
    reduce-only through a latch that cancels open orders and blocks entries until the
    account is flat with nothing pending.
    """

    def __init__(self, config: TwentyLevelBreakoutConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        self.instrument: Instrument | None = None
        self.rsi = RelativeStrengthIndex(config.rsi_period, ma_type=MovingAverageType.WILDER)
        self.ema = ExponentialMovingAverage(config.ema_period)
        self._exit_pending = False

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
        close = bar.close.as_double()
        self.rsi.update_raw(close)
        self.ema.update_raw(close)
        if not allow_orders:
            return
        iid = self.config.instrument_id
        in_position = self.portfolio.is_net_short(iid) or self.portfolio.is_net_long(iid)
        if self._exit_pending or (in_position and not self._has_protective_stop()):
            if self._latch_exit(in_position):
                return
            in_position = False
        if not self.rsi.initialized or not self.ema.initialized:
            return
        # One bracket position at a time (the source long branch is unreachable).
        if self._has_pending() or in_position:
            return
        order = source_breakout_order(
            close,
            # Nautilus RSI uses 0 to 1, while Pine ta.rsi uses 0 to 100.
            rsi=self.rsi.value * 100.0,
            ema=self.ema.value,
            rsi_threshold=float(self.config.rsi_threshold),
        )
        if order is None:
            return
        self._submit_bracket(order, close)

    def _has_protective_stop(self) -> bool:
        """True while a working reduce-only stop order protects the position."""
        iid = self.config.instrument_id
        orders = list(self.cache.orders_open(instrument_id=iid, strategy_id=self.id)) + list(
            self.cache.orders_inflight(instrument_id=iid, strategy_id=self.id),
        )
        return any(
            getattr(order, "order_type", None) == OrderType.STOP_MARKET
            and getattr(order, "is_reduce_only", False)
            for order in orders
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry on this path.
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_bracket(self, setup: BreakoutOrder, close: float) -> None:
        """Fill a triggered Pine stop order at the next bar's executable market price."""
        assert self.instrument is not None
        side = OrderSide.SELL if setup.side == "SELL" else OrderSide.BUY
        quantity = self._qty(close)
        if quantity is None:
            return
        try:
            take_profit, stop_loss = tick_aligned_exit_prices(
                setup,
                reference_price=close,
                tick_size=self.instrument.price_increment.as_double(),
            )
            tp_price = self.instrument.make_price(take_profit)
            sl_price = self.instrument.make_price(stop_loss)
        except ValueError:
            self.log.warning("Source absolute exit prices violate instrument precision")
            return
        orders = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            entry_order_type=OrderType.MARKET,
            tp_order_type=OrderType.LIMIT,
            tp_price=tp_price,
            tp_post_only=False,
            sl_order_type=OrderType.STOP_MARKET,
            sl_trigger_price=sl_price,
        )
        # Bracket children (take-profit limit, stop-market) are reduce-only.

    def _qty(self, price: float):
        """Size one opening order from the Runtime snapshot (current equity, gross, reservations)."""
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
        self.rsi.reset()
        self.ema.reset()
        self._exit_pending = False
