from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rcp-ema-breakout-bracket-flip"

def _ema_next(prev: float | None, value: float, period: int) -> float:
    alpha = 2.0 / (period + 1.0)
    if prev is None:
        return value
    return alpha * value + (1.0 - alpha) * prev


class RcpEmaBreakoutBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_long_period: PositiveInt = 80
    ema_short_period: PositiveInt = 8
    risk_reward_ratio: PositiveFloat = 2.0
    stop_lookback: PositiveInt = 3
    ema_cross_stop: bool = True
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RcpEmaBreakoutBracketFlip(Strategy):
    """RCP reversal pattern with EMA trend filter and bracket exits.

    FMZ index 5624 (Reversal-Closing-Price-Breakout-Strategy-with-Oscillating-Stop-Loss.md).
    Pine uses hl2 EMA(8/80), RCP bull/bear patterns, stop entries at high/low ± mintick,
    stop from ``lowest(stop_lookback)[1]`` (short side hard-coded ``highest(3)[1]``),
    RR take-profit, and optional EMA cross flat. Stop-buy entries approximated as market
    entries when the RCP signal bar completes (bar-only engine). ``allow_retracing`` stop
    repricing omitted. Source ``period: 30m`` → ``30-MINUTE-LAST-EXTERNAL``.
    Changelog 2026-08-21: initial port.
    Changelog 2026-09-26: Strategy Refactor V3. One position (entries only when
    flat) sized by the shared managed capital-fraction decision against the
    Runtime exposure snapshot (``order_fraction`` 0.3 of initial capital x
    leverage 1 replaces the account-balance ``notional_fraction`` 0.3). The
    existing swing stop, RR take profit and EMA-cross exits are kept; an open
    position without bracket state (e.g. after a restart) cancels open orders
    and latches reduce-only closes until flat.
    """

    def __init__(self, config: RcpEmaBreakoutBracketFlipConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        lookback = max(int(config.stop_lookback), 3) + 3
        self._highs: deque[float] = deque(maxlen=lookback)
        self._lows: deque[float] = deque(maxlen=lookback)
        self._closes: deque[float] = deque(maxlen=lookback)
        self._ema_long: float | None = None
        self._ema_short: float | None = None
        self._vol_stop_price = 0.0
        self._take_profit_price = 0.0
        self._entry_price = 0.0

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

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if self._exit_pending or ((is_long or is_short) and self._vol_stop_price <= 0.0):
            self._latch_exit()
            return
        if is_long or is_short:
            if is_long:
                if low <= self._vol_stop_price or high >= self._take_profit_price:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    self._clear_brackets()
                    is_long = False
                elif self.config.ema_cross_stop and state["ema_bear"]:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    self._clear_brackets()
                    is_long = False
            elif is_short:
                if high >= self._vol_stop_price or low <= self._take_profit_price:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    self._clear_brackets()
                    is_short = False
                elif self.config.ema_cross_stop and state["ema_bull"]:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    self._clear_brackets()
                    is_short = False

        if self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        tick = self.instrument.price_increment.as_double()
        if (
            state["long_condition"]
            and self.config.allow_long
            and not is_long
            and not is_short
            and high >= state["buy_stop"] - tick
        ):
            self._arm_brackets(long=True, entry=close, stop=state["long_stop"])
            if not self._enter(OrderSide.BUY, close):
                self._clear_brackets()
        elif (
            state["short_condition"]
            and self.config.allow_short
            and not is_long
            and not is_short
            and low <= state["sell_stop"] + tick
        ):
            self._arm_brackets(long=False, entry=close, stop=state["short_stop"])
            if not self._enter(OrderSide.SELL, close):
                self._clear_brackets()

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        hl2 = (high + low) / 2.0
        prev_lows = list(self._lows)
        prev_highs = list(self._highs)
        prev_closes = list(self._closes)

        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        self._ema_long = _ema_next(
            self._ema_long,
            hl2,
            int(self.config.ema_long_period),
        )
        self._ema_short = _ema_next(
            self._ema_short,
            hl2,
            int(self.config.ema_short_period),
        )

        if self._ema_long is None or self._ema_short is None:
            return None
        if len(prev_lows) < 2 or len(prev_highs) < 2 or len(prev_closes) < 1:
            return None

        ema_bull = self._ema_short > self._ema_long
        ema_bear = self._ema_short < self._ema_long
        rcp_bull = low < prev_lows[-1] and low < prev_lows[-2] and close > prev_closes[-1]
        rcp_bear = high > prev_highs[-1] and high > prev_highs[-2] and close < prev_closes[-1]
        tick = self.instrument.price_increment.as_double() if self.instrument is not None else 0.01
        buy_stop = high + tick
        sell_stop = low - tick
        lookback = int(self.config.stop_lookback)
        long_stop = min(list(self._lows)[-lookback - 1 : -1]) - tick if len(self._lows) > lookback else low - tick
        short_stop = max(list(self._highs)[-3:-1]) + tick if len(self._highs) >= 3 else high + tick

        long_condition = rcp_bull and ema_bull
        short_condition = rcp_bear and ema_bear
        if not trade:
            return None
        return {
            "ema_bull": ema_bull,
            "ema_bear": ema_bear,
            "long_condition": long_condition,
            "short_condition": short_condition,
            "buy_stop": buy_stop,
            "sell_stop": sell_stop,
            "long_stop": long_stop,
            "short_stop": short_stop,
        }

    def _arm_brackets(self, *, long: bool, entry: float, stop: float) -> None:
        self._entry_price = entry
        self._vol_stop_price = stop
        risk = abs(entry - stop)
        rr = float(self.config.risk_reward_ratio)
        self._take_profit_price = entry + risk * rr if long else entry - risk * rr

    def _clear_brackets(self) -> None:
        self._vol_stop_price = self._take_profit_price = self._entry_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        qty = self._qty(price)
        if qty is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )
        return True

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            reserved = snapshot.reserved_open_order_exposure
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=reserved,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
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
                "reserved_open_order_exposure": reserved,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _latch_exit(self) -> None:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending."""
        instrument_id = self.config.instrument_id
        self._exit_pending = True
        self._clear_brackets()
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._ema_long = None
        self._ema_short = None
        self._clear_brackets()
        self._exit_pending = False
