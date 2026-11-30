from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "hl-close-alpha-sma-break-bracket"


@dataclass(frozen=True)
class _BreakSignals:
    enter_long: bool
    enter_short: bool


class HlCloseAlphaSmaBreakBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    channel_length: PositiveInt = 20
    ma_length: PositiveInt = 50
    atr_length: PositiveInt = 14
    atr_multiplier: PositiveFloat = 1.5
    stop_loss_pct: PositiveFloat = 0.02
    take_profit_pct: PositiveFloat = 0.04
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class HlCloseAlphaSmaBreakBracket(Strategy):
    """Close Donchian breakout filtered by SMA and Alpha Trend brackets.

    FMZ index 5697. Pine: long when close breaks prior ``highest(close, length)``
    with close above SMA and Alpha Trend; short symmetric below ``lowest(close)``.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. Percent bracket levels are rebuilt
    every bar from the actual average entry price of the cached position
    (restart-safe); a breach cancels open orders and closes reduce-only through a
    persistent latch until actually flat with nothing pending, with no entry on that
    path. An opposite breakout closes the open position reduce-only first and defers
    the new entry until ``on_position_closed`` proves the account flat with no
    pending orders.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, avg-fill brackets
    (previously anchored to the signal close), exit latch and close-then-open flip.
    """

    def __init__(self, config: HlCloseAlphaSmaBreakBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be in [0.001, 1)")
        if not 0.0 < config.take_profit_pct < 1.0:
            raise ValueError("take_profit_pct must be in (0, 1)")
        length = int(config.channel_length)
        ma_len = int(config.ma_length)
        atr_len = int(config.atr_length)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=length + 2)
        self._ma_closes: deque[float] = deque(maxlen=ma_len)
        self._true_ranges: deque[float] = deque(maxlen=atr_len)
        self._prev_close: float | None = None
        self._prev_highest: float | None = None
        self._prev_lowest: float | None = None
        self._prev_upper_level: float | None = None
        self._prev_lower_level: float | None = None
        self._alpha_trend: float | None = None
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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        exit_hit = in_position and self._bracket_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return

        close = bar.close.as_double()
        if signals.enter_long and not is_long:
            self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif signals.enter_short and not is_short:
            self._stage(OrderSide.SELL, close, opposite_open=is_long)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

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

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop/target from the actual average fill; restart-safe (read from cache)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        sl = float(self.config.stop_loss_pct)
        tp = float(self.config.take_profit_pct)
        if is_long:
            return low <= entry * (1.0 - sl) or high >= entry * (1.0 + tp)
        return high >= entry * (1.0 + sl) or low <= entry * (1.0 - tp)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> _BreakSignals | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_highest = self._prev_highest
        prev_lowest = self._prev_lowest
        prev_upper = self._prev_upper_level
        prev_lower = self._prev_lower_level

        true_range = high - low
        if prev_close is not None:
            true_range = max(true_range, abs(high - prev_close), abs(low - prev_close))
        self._true_ranges.append(true_range)
        self._ma_closes.append(close)
        self._closes.append(close)

        length = int(self.config.channel_length)
        ma_len = int(self.config.ma_length)
        atr_len = int(self.config.atr_length)
        if len(self._closes) < length + 1 or len(self._ma_closes) < ma_len or len(self._true_ranges) < atr_len:
            self._prev_close = close
            if len(self._closes) >= length:
                window = list(self._closes)[-length:]
                self._prev_highest = max(window)
                self._prev_lowest = min(window)
            multiplier = float(self.config.atr_multiplier)
            atr = sum(self._true_ranges) / atr_len
            self._prev_upper_level = close + multiplier * atr
            self._prev_lower_level = close - multiplier * atr
            if self._alpha_trend is None:
                self._alpha_trend = close
            return None

        window = list(self._closes)[-length:]
        highest = max(window)
        lowest = min(window)
        ma = sum(self._ma_closes) / ma_len
        atr = sum(self._true_ranges) / atr_len
        multiplier = float(self.config.atr_multiplier)
        upper_level = close + multiplier * atr
        lower_level = close - multiplier * atr
        if self._alpha_trend is None or prev_lower is None or prev_upper is None:
            alpha_trend = close
        elif close > prev_lower:
            alpha_trend = max(self._alpha_trend, lower_level)
        elif close < prev_upper:
            alpha_trend = min(self._alpha_trend, upper_level)
        else:
            alpha_trend = self._alpha_trend
        self._alpha_trend = alpha_trend

        enter_long = enter_short = False
        if (
            trade
            and prev_close is not None
            and prev_highest is not None
            and prev_lowest is not None
        ):
            enter_long = (
                close > prev_highest
                and prev_close <= prev_highest
                and close > ma
                and close > alpha_trend
            )
            enter_short = (
                close < prev_lowest
                and prev_close >= prev_lowest
                and close < ma
                and close < alpha_trend
            )

        self._prev_close = close
        self._prev_highest = highest
        self._prev_lowest = lowest
        self._prev_upper_level = upper_level
        self._prev_lower_level = lower_level
        if not trade:
            return None
        return _BreakSignals(enter_long=enter_long, enter_short=enter_short)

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
        self._closes.clear()
        self._ma_closes.clear()
        self._true_ranges.clear()
        self._prev_close = None
        self._prev_highest = None
        self._prev_lowest = None
        self._prev_upper_level = None
        self._prev_lower_level = None
        self._alpha_trend = None
        self._exit_pending = False
        self._deferred_entry = None
