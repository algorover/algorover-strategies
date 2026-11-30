from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import exp, log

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

STRATEGY_SLUG = "log-price-zscore-dynamic-sl-flip"


def _pine_stdev(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    mean = sum(window) / length
    var = sum((x - mean) ** 2 for x in window) / length
    return var**0.5


class LogPriceZscoreDynamicSlFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    window: PositiveInt = 7
    z_entry_long: float = -1.825
    z_entry_short: float = 1.825
    z_stop_loss_long: float = -2.125
    z_stop_loss_short: float = 2.125
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class LogPriceZscoreDynamicSlFlip(Strategy):
    """Log-price Z-score mean reversion with volatility-adjusted stop exits.

    FMZ index 4396 (对数价格均值回归动态止损策略-Logarithmic-Price-Mean-Reversion-Dynamic-Stop-Loss-Strategy.md).
  Long when rolling Z-score <= -1.825, short when >= 1.825; take profit at
  ``exp(rolling_mean)``; dynamic stop tracks rolling std per Pine. Source
  ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Managed runtime contract: openings go only through the shared capital-fraction
    decision with the Runtime exposure snapshot and only when the account is flat
    with no pending orders. Take-profit and dynamic-stop exits cancel open orders and
    close reduce-only, latching until actually flat with nothing pending. A net
    position without recorded Z-score state (restart, or a same-bar entry whose
    Pine exit could not be sent yet) is closed through the same latch; no entry on
    that path.

    Changelog 2026-08-19: same-bar TP/SL after entry matches Pine entry-before-exit order.
    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, flat-only entries,
    exit latch and orphan-position close.
    """

    def __init__(self, config: LogPriceZscoreDynamicSlFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not (config.z_stop_loss_long <= -0.1 and config.z_stop_loss_short >= 0.1):
            raise ValueError("z_stop_loss_long must be <= -0.1 and z_stop_loss_short >= 0.1")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._log_prices: deque[float] = deque(maxlen=int(config.window) + 2)
        self._position: str = "none"
        self._entry_std = 0.0
        self._stop_loss_price = 0.0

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
        state = self._advance(bar, trade=True)
        if state is None:
            return
        close = bar.close.as_double()
        z_score, rolling_mean, rolling_std, take_profit = state
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        # A net position the Z-score state does not own (restart without stop state,
        # or a same-bar entry whose Pine exit could not be sent) is closed, never held
        # unprotected.
        orphan = in_position and (
            self._position == "none"
            or (self._position == "long" and not is_long)
            or (self._position == "short" and not is_short)
        )
        if self._exit_pending or orphan:
            self._position = "none"
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return

        if self._position == "none":
            if z_score <= float(self.config.z_entry_long):
                self._position = "long"
                self._entry_std = rolling_std
                self._stop_loss_price = exp(
                    log(close) + float(self.config.z_stop_loss_long) * rolling_std,
                )
                self._enter(OrderSide.BUY, close)
            elif z_score >= float(self.config.z_entry_short):
                self._position = "short"
                self._entry_std = rolling_std
                self._stop_loss_price = exp(
                    log(close) - float(self.config.z_stop_loss_short) * rolling_std,
                )
                self._enter(OrderSide.SELL, close)

        log_price = log(close)
        if self._position == "long":
            new_stop = exp(log_price + float(self.config.z_stop_loss_long) * rolling_std)
            if rolling_std > self._entry_std:
                self._stop_loss_price = min(self._stop_loss_price, new_stop)
            elif rolling_std < self._entry_std:
                self._stop_loss_price = max(self._stop_loss_price, new_stop)
            if close >= take_profit or close <= self._stop_loss_price:
                self._position = "none"
                if is_long:
                    self._latch_exit(True)
        elif self._position == "short":
            new_stop = exp(log_price - float(self.config.z_stop_loss_short) * rolling_std)
            if rolling_std > self._entry_std:
                self._stop_loss_price = max(self._stop_loss_price, new_stop)
            elif rolling_std < self._entry_std:
                self._stop_loss_price = min(self._stop_loss_price, new_stop)
            if close <= take_profit or close >= self._stop_loss_price:
                self._position = "none"
                if is_short:
                    self._latch_exit(True)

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

    def _advance(self, bar: Bar, *, trade: bool):
        close = bar.close.as_double()
        if close <= 0.0:
            return None
        log_price = log(close)
        self._log_prices.append(log_price)
        win = int(self.config.window)
        if len(self._log_prices) < win:
            return None
        values = list(self._log_prices)[-win:]
        rolling_mean = sum(values) / len(values)
        rolling_std = _pine_stdev(self._log_prices, win) or 0.0
        if rolling_std <= 1e-12:
            z_score = 0.0
        else:
            z_score = (log_price - rolling_mean) / rolling_std
        take_profit = exp(rolling_mean)
        if not trade:
            return None
        return z_score, rolling_mean, rolling_std, take_profit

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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._log_prices.clear()
        self._position = "none"
        self._entry_std = 0.0
        self._stop_loss_price = 0.0
        self._exit_pending = False
