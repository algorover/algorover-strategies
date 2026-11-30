from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def rma_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    return (prev * (period - 1) + value) / period


class DcbRsiMartingaleFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    allow_long: bool = True
    allow_short: bool = True
    use_martingale: bool = True
    use_rsi_filter: bool = True
    dist_avg_length: PositiveInt = 30
    dist_multiplier: PositiveFloat = 2.0
    rsi_period: PositiveInt = 7
    rsi_limit: PositiveFloat = 30.0
    max_martingale_mult: PositiveInt = 8
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.61
    max_hold_bars: PositiveInt = 480
    warmup_days: PositiveInt = 10


class DcbRsiMartingaleFlip(Strategy):
    """Noro distance close bars with fast RSI filter and martingale sizing.

    FMZ index 3646 (Trend-Following-Strategy-Based-on-Distance-with-Trailing-Stop-Loss.md).
    Long on red bar when ``dist > 2 * sma(dist, 30)`` with fast RSI below limit; short
    symmetric on green bar. Closes on favorable-color bar (long+green / short+red).
    Martingale doubles size after a losing favorable-bar exit; capped by
    ``max_martingale_mult``. Source ``period: 3m`` → ``3-MINUTE-LAST-EXTERNAL``.
    ``order_fraction`` scales Pine 100% equity lot sizing; date window omitted.

    Review 2026-08-17: Pine ``strategy.close_all`` runs after entries, so a
    favorable-color exit bar stays flat (do not reverse/re-open same bar).
    """

    def __init__(self, config: DcbRsiMartingaleFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._dist_avg = SimpleMovingAverage(int(config.dist_avg_length))
        self._fast_up: float | None = None
        self._fast_down: float | None = None
        self._last_green_close: float | None = None
        self._last_red_close: float | None = None
        self._prev_close: float | None = None
        self._martingale_mult = 1
        self._last_profit = 0
        self._exit_pending = False
        self._held_bars = 0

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

        close = bar.close.as_double()
        open_ = bar.open.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        long_sig, short_sig = self._advance(bar, trade=True)

        if self._exit_pending:
            if is_long or is_short or self._has_pending():
                self.cancel_all_orders(self.config.instrument_id)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
            self._exit_pending = False
            return

        if is_long or is_short:
            self._held_bars += 1
        else:
            self._held_bars = 0
        if self._held_bars >= self.config.max_hold_bars:
            self._exit_pending = True
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        # Pine computes ``exit`` from the incoming position, then ``entry``, then
        # ``strategy.close_all`` last — a same-bar entry would be flattened.
        exit_sig = (is_long and close > open_) or (is_short and close < open_)
        if exit_sig and (is_long or is_short):
            avg_px = self._avg_entry_price()
            if is_long:
                self._last_profit = 1 if close > avg_px else -1
            else:
                self._last_profit = 1 if close < avg_px else -1
            if self.config.use_martingale:
                if self._last_profit == -1:
                    self._martingale_mult = min(
                        self._martingale_mult * 2,
                        int(self.config.max_martingale_mult),
                    )
                else:
                    self._martingale_mult = 1
            self._exit_pending = True
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if self._has_pending():
            return

        if long_sig and self.config.allow_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                is_short = False
            if not is_long:
                self._enter(OrderSide.BUY, close)
        elif short_sig and self.config.allow_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                is_long = False
            if not is_short:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        prev_close = self._prev_close
        change = 0.0 if prev_close is None else close - prev_close
        self._prev_close = close

        up_val = max(change, 0.0)
        down_val = -min(change, 0.0)
        self._fast_up = rma_next(self._fast_up, up_val, int(self.config.rsi_period))
        self._fast_down = rma_next(self._fast_down, down_val, int(self.config.rsi_period))
        if self._fast_down == 0.0:
            fast_rsi = 100.0 if self._fast_up and self._fast_up > 0 else 0.0
        elif self._fast_up == 0.0:
            fast_rsi = 0.0
        else:
            fast_rsi = 100.0 - (100.0 / (1.0 + self._fast_up / self._fast_down))

        if close > open_:
            bar_dir = 1
            self._last_green_close = close
        elif close < open_:
            bar_dir = -1
            self._last_red_close = close
        else:
            bar_dir = 0

        long_sig = short_sig = False
        if self._last_green_close is None or self._last_red_close is None:
            return long_sig, short_sig

        dist = self._last_green_close - self._last_red_close
        self._dist_avg.update_raw(dist)

        if trade and self._dist_avg.initialized and bar_dir != 0:
            adist = float(self._dist_avg.value)
            threshold = adist * float(self.config.dist_multiplier)
            rsi_dn = fast_rsi < float(self.config.rsi_limit) or not self.config.use_rsi_filter
            rsi_up = fast_rsi > (100.0 - float(self.config.rsi_limit)) or not self.config.use_rsi_filter
            long_sig = bar_dir == -1 and dist > threshold and rsi_dn
            short_sig = bar_dir == 1 and dist > threshold and rsi_up
        return long_sig, short_sig

    def _avg_entry_price(self) -> float:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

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
                order_fraction=c.order_fraction * (self._martingale_mult if c.use_martingale else 1),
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
                strategy_slug="dcb-rsi-martingale-flip", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="dcb-rsi-martingale-flip", instrument_id=str(self.config.instrument_id),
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._held_bars = 0
        self._dist_avg.reset()
        self._fast_up = None
        self._fast_down = None
        self._last_green_close = None
        self._last_red_close = None
        self._prev_close = None
        self._martingale_mult = 1
        self._last_profit = 0
        self._exit_pending = False
