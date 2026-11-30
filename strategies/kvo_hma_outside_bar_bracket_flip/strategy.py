from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def _pine_hma(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    half = max(1, length // 2)
    sqrt_len = max(1, round(math.sqrt(length)))
    closes = list(values)

    def wma(window: list[float], period: int) -> float:
        weights = period * (period + 1) / 2.0
        return sum(price * (idx + 1) for idx, price in enumerate(window[-period:])) / weights

    wma_half_series = [wma(closes[: idx + 1], half) for idx in range(half - 1, len(closes))]
    wma_full_series = [wma(closes[: idx + 1], length) for idx in range(length - 1, len(closes))]
    if len(wma_half_series) < sqrt_len or len(wma_full_series) < sqrt_len:
        return None
    diff_series = [
        2.0 * wma_half_series[i] - wma_full_series[i]
        for i in range(len(wma_full_series))
    ]
    return wma(diff_series, sqrt_len)


STRATEGY_SLUG = "kvo-hma-outside-bar-bracket-flip"


class KvoHmaOutsideBarBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    hma_length: PositiveInt = 27
    kvo_fast: PositiveInt = 34
    kvo_slow: PositiveInt = 55
    long_take_profit_pct: PositiveFloat = 0.6
    long_stop_loss_pct: PositiveFloat = 1.2
    short_take_profit_pct: PositiveFloat = 0.75
    short_stop_loss_pct: PositiveFloat = 1.5
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class KvoHmaOutsideBarBracketFlip(Strategy):
    """Klinger outside-bar breakout with HMA filter and percent brackets.

    FMZ index 5661 (震荡突破策略Breakout-Swing-Strategy.md). Long on outside bar
    (high > prior high and low < prior low) with bullish body, raw KVO > 0, and HMA below
    close; short on inside bar pattern with KVO < 0 and HMA above close. Brackets from
    Pine ``close * pct / mintick`` literals. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (legacy ``notional_fraction`` 0.30 maps to ``order_fraction``
    0.30 at venue leverage 1). An opposite signal closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. The source close-checked percent brackets are the loss exit;
    a bracket hit latches (cancel open orders, keep closing reduce-only) until flat with
    nothing pending. After a restart without recorded bracket state, the brackets are
    rebuilt from the actual average entry price (``avg_px_open``); a position without a
    strategy position record is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    restart bracket rebuild and exit latch.
    """

    def __init__(self, config: KvoHmaOutsideBarBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.long_stop_loss_pct < 100 or not 0.1 <= config.short_stop_loss_pct < 100:
            raise ValueError("stop-loss percentages must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.hma_length)
        self._closes: deque[float] = deque(maxlen=length + 5)
        self._prev_hlc3: float | None = None
        self._kvo_fast: float | None = None
        self._kvo_slow: float | None = None
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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
        long_sig, short_sig = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if in_position and self._stop_price <= 0.0 and not self._exit_pending:
            # Restart without recorded bracket state: rebuild from the actual fill.
            self._restore_brackets(is_long)
        bracket_hit = (
            is_long and (close <= self._stop_price or close >= self._take_profit_price)
        ) or (
            is_short and (close >= self._stop_price or close <= self._take_profit_price)
        )
        if self._exit_pending or bracket_hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return

        if long_sig and not is_long:
            side = OrderSide.BUY
            self._entry_price = close
            self._stop_price = close * (1.0 - float(self.config.long_stop_loss_pct) / 100.0)
            self._take_profit_price = close * (1.0 + float(self.config.long_take_profit_pct) / 100.0)
        elif short_sig and not is_short:
            side = OrderSide.SELL
            self._entry_price = close
            self._stop_price = close * (1.0 + float(self.config.short_stop_loss_pct) / 100.0)
            self._take_profit_price = close * (1.0 - float(self.config.short_take_profit_pct) / 100.0)
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def _restore_brackets(self, is_long: bool) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        entry = float(positions[0].avg_px_open) if positions else 0.0
        if entry <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            self._exit_pending = True
            return
        self._entry_price = entry
        if is_long:
            self._stop_price = entry * (1.0 - float(self.config.long_stop_loss_pct) / 100.0)
            self._take_profit_price = entry * (1.0 + float(self.config.long_take_profit_pct) / 100.0)
        else:
            self._stop_price = entry * (1.0 + float(self.config.short_stop_loss_pct) / 100.0)
            self._take_profit_price = entry * (1.0 - float(self.config.short_take_profit_pct) / 100.0)

    def _clear_brackets(self) -> None:
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        hlc3 = (high + low + close) / 3.0
        self._closes.append(close)

        long_sig = short_sig = False
        if self._prev_hlc3 is not None:
            signed_volume = volume if hlc3 >= self._prev_hlc3 else -volume
            self._kvo_fast = _ema_next(self._kvo_fast, signed_volume, int(self.config.kvo_fast))
            self._kvo_slow = _ema_next(self._kvo_slow, signed_volume, int(self.config.kvo_slow))
        self._prev_hlc3 = hlc3

        hma = _pine_hma(self._closes, int(self.config.hma_length))
        if (
            trade
            and hma is not None
            and self._kvo_fast is not None
            and self._kvo_slow is not None
            and self._prev_high is not None
            and self._prev_low is not None
        ):
            kvo = self._kvo_fast - self._kvo_slow
            outside = high > self._prev_high and low < self._prev_low
            inside = high < self._prev_high and low > self._prev_low
            if outside and close > open_px and kvo > 0.0 and hma < close:
                long_sig = True
            if inside and close < open_px and kvo < 0.0 and hma > close:
                short_sig = True

        self._prev_high = high
        self._prev_low = low
        return long_sig, short_sig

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

    def _qty(self, price: float, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                strategy_size_multiplier=strategy_size_multiplier,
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
        self._exit_pending = False
        self._deferred_entry = None
        self._closes.clear()
        self._prev_hlc3 = None
        self._kvo_fast = None
        self._kvo_slow = None
        self._prev_high = None
        self._prev_low = None
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
