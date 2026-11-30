from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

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
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "macd-rsi-bb-pct-bracket-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class MacdRsiBbPctBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 2.0
    take_profit_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MacdRsiBbPctBracketFlip(Strategy):
    """MACD or RSI event entries with Bollinger filter and percent brackets.

    FMZ index 3961 (Multi-Indicator-Comprehensive-Trading-Strategy-Perfect-Combination-of-Momentum-Overbought-Oversold-and-Volatility.md).
    Long when MACD crosses up or RSI crosses below oversold with close above lower BB;
    short on mirrored MACD/RSI events with close below upper BB. Brackets at 2% stop /
    5% take-profit from entry close. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Managed runtime contract: one position; openings go only through the shared
    capital-fraction decision with the Runtime exposure snapshot (replaces balance-based
    sizing). An opposite signal closes reduce-only first and the new side opens only in
    ``on_position_closed`` once actually flat with nothing pending. Bracket levels are set
    at entry; after a restart (no recorded levels) they are rebuilt from the cached
    position's actual average entry, and a net position without a strategy position
    record is closed. Every bracket exit latches: cancel open orders, keep closing
    reduce-only until flat with nothing pending; no entry on a bar that is still exiting.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-first reversal,
    restart-safe brackets and exit latch.
    """

    def __init__(self, config: MacdRsiBbPctBracketFlipConfig) -> None:
        super().__init__(config)
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("macd_fast_length must be less than macd_slow_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast_length))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow_length))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._prev_macd = 0.0
        self._prev_signal = 0.0
        self._prev_rsi = 0.0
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
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        exit_now = in_position and (
            not self._ensure_brackets(long=is_long)
            or self._bracket_hit(long=is_long, high=high, low=low)
        )

        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._exit_pending or exit_now:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        if long_sig and not is_long:
            self._open_or_flip(OrderSide.BUY, close, in_position=is_short)
        elif short_sig and not is_short:
            self._open_or_flip(OrderSide.SELL, close, in_position=is_long)

    def _open_or_flip(self, side: OrderSide, close: float, *, in_position: bool) -> None:
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_brackets()
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _set_brackets(self, entry: float, *, long: bool) -> None:
        sl_frac = float(self.config.stop_loss_pct) / 100.0
        tp_frac = float(self.config.take_profit_pct) / 100.0
        if long:
            self._stop_price = entry * (1.0 - sl_frac)
            self._take_profit_price = entry * (1.0 + tp_frac)
        else:
            self._stop_price = entry * (1.0 + sl_frac)
            self._take_profit_price = entry * (1.0 - tp_frac)

    def _ensure_brackets(self, *, long: bool) -> bool:
        """Rebuild missing bracket levels from the actual average entry (restart-safe).

        Returns False when the open position cannot be protected (no strategy position
        record or no usable average entry), so the caller closes it.
        """
        if self._stop_price > 0.0:
            return True
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        self._set_brackets(entry, long=long)
        return True

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _bb_bands(self) -> tuple[float, float] | None:
        if len(self._closes) < self._closes.maxlen:
            return None
        values = list(self._closes)
        basis = sum(values) / len(values)
        deviation = sqrt(sum((v - basis) ** 2 for v in values) / len(values))
        mult = float(self.config.bb_mult)
        return basis - mult * deviation, basis + mult * deviation

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        self._closes.append(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        self._rsi.update_raw(close)
        if not (
            self._macd_fast.initialized
            and self._macd_slow.initialized
            and self._rsi.initialized
        ):
            return None
        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            return None
        bands = self._bb_bands()
        if bands is None:
            return None
        lower, upper = bands
        signal_line = float(self._macd_signal.value)
        rsi_val = float(self._rsi.value) * 100.0
        ob = float(self.config.rsi_overbought)
        os_level = float(self.config.rsi_oversold)
        macd_cross_up = _crossed_over(self._prev_macd, self._prev_signal, macd_line, signal_line)
        macd_cross_dn = _crossed_under(self._prev_macd, self._prev_signal, macd_line, signal_line)
        rsi_cross_os = _crossed_under(self._prev_rsi, os_level, rsi_val, os_level)
        rsi_cross_ob = _crossed_over(self._prev_rsi, ob, rsi_val, ob)
        long_sig = (macd_cross_up or rsi_cross_os) and close > lower
        short_sig = (macd_cross_dn or rsi_cross_ob) and close < upper
        self._prev_macd = macd_line
        self._prev_signal = signal_line
        self._prev_rsi = rsi_val
        if not trade:
            return long_sig, short_sig
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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
        self._set_brackets(price, long=side == OrderSide.BUY)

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
