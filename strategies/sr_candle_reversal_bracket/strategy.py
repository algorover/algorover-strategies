from __future__ import annotations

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


STRATEGY_SLUG = "sr-candle-reversal-bracket"


class SrCandleReversalBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    support_resistance_lookback: PositiveInt = 50
    reversal_tolerance: PositiveFloat = 0.01
    take_profit_pct: PositiveFloat = 3.0
    stop_loss_pct: PositiveFloat = 1.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SrCandleReversalBracket(Strategy):
    """Hammer/engulfing/doji reversals at rolling Donchian S/R with percent brackets.

    FMZ index 3424 (基于支撑位和阻力位反转形态的量化交易策略-Quantitative-Trading-Strategy-Based-on-Reversal-Patterns-at-Support-and-Resistance-Levels.md).
    Support/resistance are ``ta.lowest(low)`` / ``ta.highest(high)`` over the lookback.
    Long near support or short near resistance on candle patterns; Pine bracket uses
    bar low/high for stop and close for take-profit. Source ``period: 2h`` →
    ``2-HOUR-LAST-EXTERNAL``. Managed ``order_fraction`` sizing replaces Pine equity sizing.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). A
    reversal closes reduce-only first and opens the new side (with its brackets) only in
    ``on_position_closed`` once the account is flat with no pending orders. The source
    brackets (stop beyond the signal-bar extreme, target from the signal close) are kept;
    after a restart without bracket state they are rebuilt from the actual average fill
    (``avg_px_open``), a position without a strategy position record is closed, and a
    bracket exit cancels orders and latches reduce-only closes until flat with nothing
    pending (no entry on that bar).
    """

    def __init__(self, config: SrCandleReversalBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        if not 0.0 < config.take_profit_pct:
            raise ValueError("take_profit_pct must be positive")
        lb = int(config.support_resistance_lookback)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._highs: deque[float] = deque(maxlen=lb)
        self._lows: deque[float] = deque(maxlen=lb)
        self._prev_open: float | None = None
        self._prev_close: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float, float] | None = None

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
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        high = bar.high.as_double()
        low = bar.low.as_double()
        missing_record = False
        if in_position and self._stop_price <= 0.0 and not self._exit_pending:
            # Restart without bracket state: rebuild it from the actual average fill.
            missing_record = not self._rebuild_brackets(is_long=is_long)
        hit = missing_record or (in_position and self._bracket_hit(long=is_long, high=high, low=low))
        if self._exit_pending or hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        long_sig, short_sig, bar_low, bar_high, close = signals
        sl_pct = float(self.config.stop_loss_pct) / 100.0
        tp_pct = float(self.config.take_profit_pct) / 100.0
        if long_sig:
            side, opposite, current = OrderSide.BUY, is_short, is_long
            stop, target = bar_low * (1.0 - sl_pct), close * (1.0 + tp_pct)
        elif short_sig:
            side, opposite, current = OrderSide.SELL, is_long, is_short
            stop, target = bar_high * (1.0 + sl_pct), close * (1.0 - tp_pct)
        else:
            return
        if opposite:
            # Close reduce-only first; the new side opens only once actually flat.
            self._deferred_entry = (side, close, stop, target)
            self.close_all_positions(iid, reduce_only=True)
            return
        if not current:
            self._enter(side, close)
        # Source strategy.exit re-arms the bracket on every same-side signal.
        self._stop_price = stop
        self._take_profit_price = target

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, float, float, float] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        self._highs.append(high)
        self._lows.append(low)
        lb = int(self.config.support_resistance_lookback)
        if len(self._lows) < lb or self._prev_open is None or self._prev_close is None:
            self._prev_open = open_
            self._prev_close = close
            return None

        support = min(self._lows)
        resistance = max(self._highs)
        tol = float(self.config.reversal_tolerance)

        at_support = low <= support * (1.0 + tol)
        at_resistance = high >= resistance * (1.0 - tol)
        hammer = self._is_hammer(open_, high, low, close)
        engulf = self._is_engulfing(self._prev_open, self._prev_close, open_, close)
        doji = self._is_doji(open_, high, low, close)

        long_sig = (hammer or engulf or doji) and at_support
        short_sig = (hammer or engulf or doji) and at_resistance

        self._prev_open = open_
        self._prev_close = close
        if not trade:
            return None
        return long_sig, short_sig, low, high, close

    @staticmethod
    def _is_hammer(open_: float, high: float, low: float, close: float) -> bool:
        body = abs(close - open_)
        if body <= 0.0:
            body = 1e-12
        if open_ > close:
            lower_wick = close - low if low < close else open_ - low
        else:
            lower_wick = open_ - low if low < open_ else close - low
        upper_wick = high - max(open_, close)
        return lower_wick > body * 2.0 and upper_wick < body

    @staticmethod
    def _is_engulfing(
        prev_open: float,
        prev_close: float,
        open_: float,
        close: float,
    ) -> bool:
        bullish = (
            prev_close < prev_open
            and close > open_
            and close > prev_open
            and open_ < prev_close
        )
        bearish = (
            prev_close > prev_open
            and close < open_
            and close < prev_open
            and open_ > prev_close
        )
        return bullish or bearish

    @staticmethod
    def _is_doji(open_: float, high: float, low: float, close: float) -> bool:
        span = high - low
        if span <= 0.0:
            return True
        return abs(open_ - close) <= span * 0.1

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, stop, target = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._stop_price = stop
        self._take_profit_price = target
        self._enter(side, price)

    def _rebuild_brackets(self, *, is_long: bool) -> bool:
        """Rebuild stop/target from ``avg_px_open``; False when there is no position record."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        entry = float(positions[0].avg_px_open) if positions else 0.0
        if entry <= 0.0:
            return False
        sl_pct = float(self.config.stop_loss_pct) / 100.0
        tp_pct = float(self.config.take_profit_pct) / 100.0
        if is_long:
            self._stop_price = entry * (1.0 - sl_pct)
            self._take_profit_price = entry * (1.0 + tp_pct)
        else:
            self._stop_price = entry * (1.0 + sl_pct)
            self._take_profit_price = entry * (1.0 - tp_pct)
        return True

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
        self._highs.clear()
        self._lows.clear()
        self._prev_open = None
        self._prev_close = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
