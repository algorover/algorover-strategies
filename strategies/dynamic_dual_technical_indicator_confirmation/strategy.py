from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.contingent_orders import contingent_orders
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
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide, OrderType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "dynamic-dual-technical-indicator-confirmation"
_STOP_ORDER_TYPES = (OrderType.STOP_MARKET, OrderType.STOP_LIMIT)


class _CommodityChannelIndex:
    """Compute Pine ``ta.cci(close, length)`` from a rolling close window."""

    def __init__(self, length: int) -> None:
        self._values: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, close: float) -> None:
        self._values.append(close)
        if len(self._values) < self._values.maxlen:
            self.value = None
            return
        mean = sum(self._values) / len(self._values)
        mean_deviation = sum(abs(value - mean) for value in self._values) / len(self._values)
        self.value = 0.0 if mean_deviation == 0.0 else (close - mean) / (0.015 * mean_deviation)


def _entry_signal(
    rsi: float,
    cci: float,
    *,
    rsi_overbought: float,
    rsi_oversold: float,
    cci_overbought: float,
    cci_oversold: float,
) -> OrderSide | None:
    """Return the FMZ entry side, or ``None`` when dual confirmation is absent."""
    if rsi < rsi_oversold and cci < cci_oversold:
        return OrderSide.BUY
    if rsi > rsi_overbought and cci > cci_overbought:
        return OrderSide.SELL
    return None


def _bracket_prices(
    side: OrderSide,
    signal_close: float,
    stop_loss_pct: float,
    risk_reward_ratio: float,
) -> tuple[float, float]:
    """Return ``(stop, take_profit)`` prices calculated from the signal close."""
    stop_fraction = stop_loss_pct / 100.0
    if side == OrderSide.BUY:
        stop = signal_close * (1.0 - stop_fraction)
        take_profit = signal_close + (signal_close - stop) * risk_reward_ratio
    else:
        stop = signal_close * (1.0 + stop_fraction)
        take_profit = signal_close - (stop - signal_close) * risk_reward_ratio
    return stop, take_profit


class DynamicDualTechnicalIndicatorConfirmationConfig(
    ManagedStrategyConfig, frozen=True, kw_only=True,
):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    rsi_overbought: float = 80.0
    rsi_oversold: float = 20.0
    cci_length: PositiveInt = 20
    cci_overbought: float = 200.0
    cci_oversold: float = -200.0
    risk_reward_ratio: PositiveFloat = 2.0
    fixed_stop_loss_pct: PositiveFloat = 1.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class DynamicDualTechnicalIndicatorConfirmation(Strategy):
    """Trade five-minute RSI and CCI extremes with fixed risk brackets.

    This ports FMZ strategy 477535 without adding trend or volatility filters.
    Signals use strict Pine comparisons on bar close. Bracket prices are based on
    the signal close, matching the source even when the market entry fills later.

    Managed runtime contract: one netting position. The bracket entry is sized
    by the shared capital-fraction decision against the Runtime exposure
    snapshot; its stop-loss and take-profit legs are reduce-only. A reversal
    cancels orders and closes reduce-only first, and the deferred bracket opens
    only once the strategy is flat with no working orders.

    Restart protection (2026-09-26): every live bar, a net position without an open
    (or in-flight) reduce-only stop gets its stop and target re-submitted from the
    cached position's ``avg_px_open`` with ``fixed_stop_loss_pct``; without a single
    strategy position record, or when that stop is already crossed, the position is
    closed through a reduce-only exit latch that blocks entries until flat with
    nothing pending. Re-created legs left once flat are cancelled.
    """

    def __init__(self, config: DynamicDualTechnicalIndicatorConfirmationConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.0 < config.fixed_stop_loss_pct < 100.0:
            raise ValueError("fixed_stop_loss_pct must be in (0, 100)")
        self.instrument: Instrument | None = None
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._cci = _CommodityChannelIndex(int(config.cci_length))
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        side = self._advance(bar)
        if side is None:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        close = bar.close.as_double()
        if (is_long and side == OrderSide.SELL) or (is_short and side == OrderSide.BUY):
            self._deferred_entry = (side, close)
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if not is_long and not is_short and not self._has_active_orders():
            self._submit_bracket(side, close)

    def _advance(self, bar: Bar) -> OrderSide | None:
        close = bar.close.as_double()
        self._rsi.update_raw(close)
        self._cci.update(close)
        if not self._rsi.initialized or not self._cci.initialized:
            return None
        assert self._cci.value is not None
        return _entry_signal(
            float(self._rsi.value) * 100.0,
            self._cci.value,
            rsi_overbought=float(self.config.rsi_overbought),
            rsi_oversold=float(self.config.rsi_oversold),
            cci_overbought=float(self.config.cci_overbought),
            cci_oversold=float(self.config.cci_oversold),
        )

    def _restart_guard(self, close: float) -> bool:
        """Re-create a lost reduce-only stop after a restart; True while the exit latch runs.

        Orders pending acceptance count as present, so an in-flight stop is never duplicated.
        """
        instrument_id = self.config.instrument_id
        if self._exit_pending:
            return self._latch_exit()
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        inflight = self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        open_orders = self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        if not (is_long or is_short):
            # Flat: reduce-only legs left by a re-created stop/target are orphans.
            if open_orders and not inflight and all(o.is_reduce_only for o in open_orders):
                for order in open_orders:
                    self.cancel_order(order)
            return False
        if inflight or any(
            o.is_reduce_only and o.order_type in _STOP_ORDER_TYPES for o in open_orders
        ):
            return False
        positions = self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
        entry = float(positions[0].avg_px_open) if len(positions) == 1 else 0.0
        if entry <= 0.0 or positions[0].is_long != is_long:
            return self._latch_exit()
        stop, take_profit = _bracket_prices(
            OrderSide.BUY if is_long else OrderSide.SELL,
            entry,
            float(self.config.fixed_stop_loss_pct),
            float(self.config.risk_reward_ratio),
        )
        if close <= stop if is_long else close >= stop:
            return self._latch_exit()
        for order in open_orders:
            if order.is_reduce_only:
                self.cancel_order(order)
        exit_side = OrderSide.SELL if is_long else OrderSide.BUY
        quantity = positions[0].quantity
        self.submit_order(
            self.order_factory.stop_market(
                instrument_id=instrument_id,
                order_side=exit_side,
                quantity=quantity,
                trigger_price=self.instrument.make_price(stop),
                reduce_only=True,
            ),
        )
        if take_profit > 0.0:
            self.submit_order(
                self.order_factory.limit(
                    instrument_id=instrument_id,
                    order_side=exit_side,
                    quantity=quantity,
                    price=self.instrument.make_price(take_profit),
                    reduce_only=True,
                ),
            )
        return False

    def _latch_exit(self) -> bool:
        """Cancel orders and close reduce-only until flat with nothing pending."""
        instrument_id = self.config.instrument_id
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_active_orders():
            return True
        self._exit_pending = False
        return False

    def _has_active_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_bracket(self, side: OrderSide, signal_close: float) -> None:
        quantity = self._quantity(signal_close)
        if quantity is None:
            return
        stop, take_profit = _bracket_prices(
            side,
            signal_close,
            float(self.config.fixed_stop_loss_pct),
            float(self.config.risk_reward_ratio),
        )
        assert self.instrument is not None
        order_list = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            tp_price=self.instrument.make_price(take_profit),
            tp_post_only=False,
            sl_trigger_price=self.instrument.make_price(stop),
        )

    def _quantity(self, price: float) -> Quantity | None:
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._try_deferred_entry()

    def on_order_canceled(self, event) -> None:
        self._try_deferred_entry()

    def _try_deferred_entry(self) -> None:
        """Open a deferred reversal only when actually flat with no working orders."""
        if self._deferred_entry is None:
            return
        instrument_id = self.config.instrument_id
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            return
        if self._has_active_orders():
            return
        side, signal_close = self._deferred_entry
        self._deferred_entry = None
        self._submit_bracket(side, signal_close)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._rsi.reset()
        self._cci = _CommodityChannelIndex(int(self.config.cci_length))
        self._deferred_entry = None
        self._exit_pending = False
