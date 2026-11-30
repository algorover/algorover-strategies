from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ha-shadowless-vwap-pct-bracket-flip"


def _next_heikin_ashi(
    open_price: float,
    high_price: float,
    low_price: float,
    close_price: float,
    previous_open: float | None,
    previous_close: float | None,
) -> tuple[float, float, float, float]:
    heikin_close = (open_price + high_price + low_price + close_price) / 4.0
    if previous_open is None or previous_close is None:
        heikin_open = (open_price + close_price) / 2.0
    else:
        heikin_open = (previous_open + previous_close) / 2.0
    heikin_high = max(high_price, heikin_open, heikin_close)
    heikin_low = min(low_price, heikin_open, heikin_close)
    return heikin_open, heikin_high, heikin_low, heikin_close


class _SessionVwap:
    def __init__(self) -> None:
        self._cum_pv = 0.0
        self._cum_vol = 0.0
        self._session_day: int | None = None
        self.value: float | None = None

    def update(self, *, typical: float, volume: float, ts_event: int) -> float | None:
        day = ts_event // 86_400_000_000_000
        if self._session_day != day:
            self._session_day = day
            self._cum_pv = 0.0
            self._cum_vol = 0.0
        if volume <= 0.0:
            volume = 1.0
        self._cum_pv += typical * volume
        self._cum_vol += volume
        self.value = self._cum_pv / self._cum_vol if self._cum_vol > 0.0 else typical
        return self.value

    def reset(self) -> None:
        self._cum_pv = 0.0
        self._cum_vol = 0.0
        self._session_day = None
        self.value = None


class HaShadowlessVwapPctBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    take_profit_pct: PositiveFloat = 1.67
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class HaShadowlessVwapPctBracketFlip(Strategy):
    """Shadowless Heikin-Ashi with session VWAP filter and percent bracket exits.

    FMZ index 5502 (进阶版无影线平均K线与成交量加权平均价格交易系统-Advanced-Shadowless-Heikin-Ashi-with-VWAP-Trading-System.md).
    Long on green shadowless HA above VWAP; short on red shadowless HA below VWAP;
    exit at breakeven or ``take_profit_pct`` (Pine 50-point target converted from
    ETH scale). Intraday 15:01 IST timed exit omitted on daily bars. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot. An entry signal while a position is open or being
    closed closes it reduce-only first and defers the entry until
    ``on_position_closed`` proves the account flat with no pending orders. The source
    breakeven exit (close through the signal-close entry reference) is the loss exit:
    it cancels open orders and closes reduce-only through a persistent latch until flat
    with nothing pending, with no entry on that bar. After a restart without a recorded
    entry reference it is rebuilt from ``avg_px_open``; a net position without a
    strategy position record is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    latched breakeven loss exit and restart reference rebuild.
    """

    def __init__(self, config: HaShadowlessVwapPctBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._vwap = _SessionVwap()
        self._prev_ha_open: float | None = None
        self._prev_ha_close: float | None = None
        self._entry_price = 0.0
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
        trade_id = self.config.instrument_id
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        loss_hit = in_position and self._loss_exit_hit(close, is_long=is_long)
        if self._exit_pending or loss_hit:
            self._entry_price = 0.0
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return
        tp_frac = float(self.config.take_profit_pct) / 100.0
        close_issued = False
        if is_long and self._entry_price > 0.0:
            if close - self._entry_price >= self._entry_price * tp_frac:
                self.close_all_positions(trade_id, reduce_only=True)
                self._entry_price = 0.0
                close_issued = True
                is_long = False
        elif is_short and self._entry_price > 0.0:
            if self._entry_price - close >= self._entry_price * tp_frac:
                self.close_all_positions(trade_id, reduce_only=True)
                self._entry_price = 0.0
                close_issued = True
                is_short = False
        if signals["buy"] and self.config.allow_long and not is_long:
            if is_short or close_issued:
                self._flip(OrderSide.BUY, close, close_issued=close_issued)
            else:
                self._enter(OrderSide.BUY, close)
            self._entry_price = close
        elif signals["sell"] and self.config.allow_short and not is_short:
            if is_long or close_issued:
                self._flip(OrderSide.SELL, close, close_issued=close_issued)
            else:
                self._enter(OrderSide.SELL, close)
            self._entry_price = close

    def _loss_exit_hit(self, close: float, *, is_long: bool) -> bool:
        """Source breakeven exit; rebuilds the entry reference after a restart."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._entry_price <= 0.0:
            entry = float(positions[0].avg_px_open)
            if entry <= 0.0:
                return True
            self._entry_price = entry
        if is_long:
            return close < self._entry_price
        return close > self._entry_price

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        typical = (high + low + close) / 3.0
        vwap = self._vwap.update(typical=typical, volume=volume, ts_event=bar.ts_event)
        ha_open, ha_high, ha_low, ha_close = _next_heikin_ashi(
            open_px,
            high,
            low,
            close,
            self._prev_ha_open,
            self._prev_ha_close,
        )
        self._prev_ha_open = ha_open
        self._prev_ha_close = ha_close
        if vwap is None:
            return None
        no_upper = ha_high == max(ha_open, ha_close)
        no_lower = ha_low == min(ha_open, ha_close)
        is_green = ha_close > ha_open
        is_red = ha_close < ha_open
        if not trade:
            return None
        return {
            "buy": is_green and no_lower and close > vwap,
            "sell": is_red and no_upper and close < vwap,
        }

    def _flip(self, side: OrderSide, price: float, *, close_issued: bool) -> None:
        """Close the open position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        if not close_issued:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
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
        self._vwap.reset()
        self._prev_ha_open = None
        self._prev_ha_close = None
        self._entry_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
