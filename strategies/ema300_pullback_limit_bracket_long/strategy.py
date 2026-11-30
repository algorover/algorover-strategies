from __future__ import annotations

from datetime import timedelta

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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide, TimeInForce
from nautilus_trader.model.orders import LimitOrder
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema300-pullback-limit-bracket-long"


class Ema300PullbackLimitBracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_length: PositiveInt = 30
    slow_ema_length: PositiveInt = 300
    take_profit_pct: PositiveFloat = 10.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 400
    fill_stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Ema300PullbackLimitBracketLong(Strategy):
    """EMA300 trend filter with limit pullback entry and percent bracket.

    FMZ index 5410 (趋势跟踪型EMA双线限价买入策略-Dual-EMA-Trend-Following-Strategy-with-Limit-Buy-Entry.md).
    When ``close > ema300``, limit buy at ``ema30`` (Pine input label EMA20 uses length 30);
    while long, exit at ``ema30*(1±pct)`` refreshed each bar. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. Pine last-30-days filter omitted (framework uses
    ``backtest.days=90``). Review 2026-08-21: resting GTC limit at fast EMA when trend
    filter holds (was same-bar market touch only).

    Managed runtime contract (V3): one resting GTC limit entry at a time, sized by the
    shared capital-fraction decision at the limit price against the Runtime exposure
    snapshot. A resting entry is never re-sized while it is live, because the engine
    already reserves its notional; when the fast EMA moves, the old limit is cancelled
    first and the replacement is sized only after the cancel is confirmed. Bracket
    hits, and a migration-added fill-based backstop (``fill_stop_loss_pct`` from the
    actual average fill, checked on completed bars), cancel orders and latch
    reduce-only closes until actually flat with no pending orders.
    """

    def __init__(self, config: Ema300PullbackLimitBracketLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.001, 100)")
        if not 0.1 <= config.fill_stop_loss_pct < 100.0:
            raise ValueError("fill_stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_ema = ExponentialMovingAverage(int(config.fast_ema_length))
        self._slow_ema = ExponentialMovingAverage(int(config.slow_ema_length))
        self._entry_order: LimitOrder | None = None
        self._replace_price: float | None = None
        self._exit_pending = False
        self._vol_stop = 0.0
        self._take_profit_price = 0.0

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
        self._replace_price = None
        if self._exit_pending or self._stop_breached(bar):
            self._clear_brackets()
            self._latch_exit()
            return
        low = bar.low.as_double()
        high = bar.high.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if state is None:
            if is_long:
                # Indicators not ready (e.g. short restart history): anchor the
                # bracket on the actual average fill so the long is never unprotected.
                anchor = self._average_entry()
                if anchor is None:
                    self._latch_exit()
                    return
                self._refresh_brackets(anchor)
                if low <= self._vol_stop or high >= self._take_profit_price:
                    self._clear_brackets()
                    self._latch_exit()
            return

        if is_long:
            self._cancel_entry_order()
            self._refresh_brackets(state["fast_ema"])
            if low <= self._vol_stop or high >= self._take_profit_price:
                self._clear_brackets()
                self._latch_exit()
            return

        if state["long_filter"]:
            self._sync_limit_entry(float(state["fast_ema"]))
        else:
            self._cancel_entry_order()

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        close = bar.close.as_double()
        self._fast_ema.update_raw(close)
        self._slow_ema.update_raw(close)
        if not self._fast_ema.initialized or not self._slow_ema.initialized:
            return None
        fast = float(self._fast_ema.value)
        slow = float(self._slow_ema.value)
        return {
            "fast_ema": fast,
            "slow_ema": slow,
            "long_filter": close > slow,
        }

    def _refresh_brackets(self, ema_price: float) -> None:
        tp = float(self.config.take_profit_pct) / 100.0
        sl = float(self.config.stop_loss_pct) / 100.0
        self._take_profit_price = ema_price * (1.0 + tp)
        self._vol_stop = ema_price * (1.0 - sl)

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        for position in positions:
            average = float(position.avg_px_open)
            if average > 0.0:
                return average
        return None

    def _clear_brackets(self) -> None:
        self._vol_stop = 0.0
        self._take_profit_price = 0.0

    def _entry_live(self) -> bool:
        return self._entry_order is not None and not self._entry_order.is_closed

    def _cancel_entry_order(self) -> None:
        self._replace_price = None
        if self._entry_live():
            self.cancel_order(self._entry_order)
        self._entry_order = None

    def _sync_limit_entry(self, limit_price: float) -> None:
        assert self.instrument is not None
        price = self.instrument.make_price(limit_price)
        if self._entry_live():
            if self._entry_order.price == price:
                # Keep the resting order: its notional is already reserved by the engine.
                return
            # Re-price by cancel-then-replace; size the replacement only after the
            # engine has released the old reservation (see on_order_canceled).
            self._replace_price = limit_price
            self.cancel_order(self._entry_order)
            return
        if self._has_pending():
            return
        self._submit_limit_entry(limit_price)

    def _submit_limit_entry(self, limit_price: float) -> None:
        assert self.instrument is not None
        quantity = self._qty(limit_price)
        if quantity is None:
            return
        self._entry_order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
            price=self.instrument.make_price(limit_price),
            time_in_force=TimeInForce.GTC,
        )
        self.submit_order(self._entry_order)

    def on_order_canceled(self, event) -> None:
        order = self._entry_order
        if order is None or event.client_order_id != order.client_order_id:
            return
        self._entry_order = None
        replace_price = self._replace_price
        self._replace_price = None
        if replace_price is None or self._exit_pending:
            return
        if self.portfolio.is_net_long(self.config.instrument_id) or self._has_pending():
            return
        self._submit_limit_entry(replace_price)

    def on_order_filled(self, event) -> None:
        order = self._entry_order
        if order is None or event.client_order_id != order.client_order_id:
            return
        if order.is_closed:
            self._entry_order = None
        fast = float(self._fast_ema.value) if self._fast_ema.initialized else event.last_px.as_double()
        self._refresh_brackets(fast)

    def _stop_breached(self, bar: Bar) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        pct = float(self.config.fill_stop_loss_pct)
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        for position in positions:
            average = float(position.avg_px_open)
            if average <= 0.0:
                continue
            if position.is_long and bar.low.as_double() * 100.0 <= average * (100.0 - pct):
                return True
            if position.is_short and bar.high.as_double() * 100.0 >= average * (100.0 + pct):
                return True
        return False

    def _has_pending(self) -> bool:
        instrument_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _qty(self, price: float):
        """Size an opening from the Runtime snapshot; never assume zero exposure."""
        instrument = self.instrument
        assert instrument is not None
        config = self.config
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [config.instrument_id], fallback_price=price,
            )
            decision = capital_fraction_decision(
                initial_capital=config.initial_capital,
                leverage=config.leverage,
                order_fraction=config.order_fraction,
                max_total_exposure_fraction=config.max_total_exposure_fraction,
                max_equivalent_leverage=config.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(instrument.multiplier),
                min_quantity=(
                    float(instrument.min_quantity) if instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(instrument.min_notional) if instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(config.instrument_id),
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
        self._cancel_entry_order()
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast_ema.reset()
        self._slow_ema.reset()
        self._entry_order = None
        self._replace_price = None
        self._exit_pending = False
        self._clear_brackets()
