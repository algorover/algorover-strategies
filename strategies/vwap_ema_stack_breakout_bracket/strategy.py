from __future__ import annotations

from collections import deque
from datetime import datetime
from datetime import timedelta
from datetime import timezone

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "vwap-ema-stack-breakout-bracket"


class VwapEmaStackBreakoutBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast: PositiveInt = 10
    ema_mid: PositiveInt = 20
    ema_slow: PositiveInt = 200
    atr_period: PositiveInt = 14
    swing_lookback: PositiveInt = 10
    reward_risk_ratio: PositiveFloat = 2.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class VwapEmaStackBreakoutBracket(Strategy):
    """VWAP and EMA stack alignment breakout with ATR swing stop and 1:2 take-profit.

    FMZ index 3790 (Multi-Timeframe-VWAP-and-EMA-Breakout-Trading-Strategy.md). Long when
    price and EMA10/20/200 sit above session VWAP with bullish stack ordering; short mirror.
    Stop at ``lowest(low,10) - ATR`` / ``highest(high,10) + ATR``; take-profit at 1:2 risk
    (Pine also sets 1:3 exit — port uses the nearer 1:2 target). Source ``period: 2h`` →
    ``2-HOUR-LAST-EXTERNAL``.

    Strategy Refactor V3: opening orders go only through the shared managed capital-fraction
    decision with the Runtime exposure snapshot (the source percent-of-equity
    ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). A reversal closes
    reduce-only first and opens the new side (with its signal-bar brackets) in
    ``on_position_closed`` once the account is flat with nothing pending. A stop breach
    cancels open orders and latches reduce-only closes until flat with nothing pending (no
    entry on that bar). An open position without bracket state (restart) cannot rebuild the
    ATR swing stop and is closed through the same latch.
    """

    def __init__(self, config: VwapEmaStackBreakoutBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast))
        self._ema_mid = ExponentialMovingAverage(int(config.ema_mid))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow))
        self._atr = AverageTrueRange(int(config.atr_period), ma_type=MovingAverageType.WILDER)
        self._lows: deque[float] = deque(maxlen=int(config.swing_lookback))
        self._highs: deque[float] = deque(maxlen=int(config.swing_lookback))
        self._session_date = None
        self._session_pv = 0.0
        self._session_volume = 0.0
        self._stop_price: float | None = None
        self._take_profit_price: float | None = None
        self._deferred_levels: tuple[float, float] | None = None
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
        long_cond, short_cond, atr_val = self._advance(bar, trade=True)
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        self._deferred_levels = None
        iid = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and self._stop_price is None):
            # Missing bracket state (restart): the ATR swing stop cannot be rebuilt, so exit.
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        closing = False
        if in_position:
            assert self._stop_price is not None and self._take_profit_price is not None
            if is_long:
                stop_hit = low <= self._stop_price
                tp_hit = high >= self._take_profit_price
            else:
                stop_hit = high >= self._stop_price
                tp_hit = low <= self._take_profit_price
            if stop_hit:
                self._clear_brackets()
                self._latch_exit(True)
                return
            if tp_hit:
                self._clear_brackets()
                self.close_all_positions(iid, reduce_only=True)
                closing = True

        if self._has_pending() or atr_val is None:
            return

        rr = float(self.config.reward_risk_ratio)
        if long_cond and not is_long:
            side = OrderSide.BUY
            stop = min(self._lows) - atr_val
            take_profit = close + (close - stop) * rr
        elif short_cond and not is_short:
            side = OrderSide.SELL
            stop = max(self._highs) + atr_val
            take_profit = close - (stop - close) * rr
        else:
            return
        if in_position:
            # Close reduce-only first; the new side opens only once actually flat.
            if not closing:
                self.close_all_positions(iid, reduce_only=True)
            self._deferred_entry = (side, close)
            self._deferred_levels = (stop, take_profit)
            return
        self._open(side, close, stop, take_profit)

    def _open(self, side: OrderSide, price: float, stop: float, take_profit: float) -> None:
        self._enter(side, price)
        self._stop_price = stop
        self._take_profit_price = take_profit

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        levels = self._deferred_levels
        self._deferred_entry = None
        self._deferred_levels = None
        if levels is None or self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price, *levels)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, float | None]:
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()

        session_date = datetime.fromtimestamp(
            bar.ts_event / 1_000_000_000,
            timezone.utc,
        ).date()
        if session_date != self._session_date:
            self._session_date = session_date
            self._session_pv = 0.0
            self._session_volume = 0.0
        self._session_pv += close * volume
        self._session_volume += volume
        vwap = self._session_pv / self._session_volume if self._session_volume > 0.0 else close

        self._lows.append(low)
        self._highs.append(high)
        self._ema_fast.update_raw(close)
        self._ema_mid.update_raw(close)
        self._ema_slow.update_raw(close)
        self._atr.update_raw(high, low, close)

        if not (
            self._ema_fast.initialized
            and self._ema_mid.initialized
            and self._ema_slow.initialized
            and self._atr.initialized
            and len(self._lows) >= int(self.config.swing_lookback)
            and len(self._highs) >= int(self.config.swing_lookback)
        ):
            return False, False, None

        ema_fast = float(self._ema_fast.value)
        ema_mid = float(self._ema_mid.value)
        ema_slow = float(self._ema_slow.value)
        atr_val = float(self._atr.value)

        long_cond = short_cond = False
        if trade:
            long_cond = (
                close > vwap
                and close > ema_slow
                and close > ema_fast
                and close > ema_mid
                and close > open_
                and vwap > ema_slow
                and ema_fast > ema_mid
                and ema_mid > vwap
            )
            short_cond = (
                close < vwap
                and close < ema_slow
                and close < ema_fast
                and close < ema_mid
                and close < open_
                and vwap < ema_slow
                and ema_fast < ema_mid
                and ema_mid < vwap
            )
        return long_cond, short_cond, atr_val

    def _clear_brackets(self) -> None:
        self._stop_price = None
        self._take_profit_price = None

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry on this path.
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
        """Size one opening order from the Runtime snapshot (current equity, gross, reservations)."""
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
        self._ema_fast.reset()
        self._ema_mid.reset()
        self._ema_slow.reset()
        self._atr.reset()
        self._lows.clear()
        self._highs.clear()
        self._session_date = None
        self._session_pv = 0.0
        self._session_volume = 0.0
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
        self._deferred_levels = None
