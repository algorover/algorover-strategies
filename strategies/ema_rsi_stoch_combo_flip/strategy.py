from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-rsi-stoch-combo-flip"


class EmaRsiStochComboFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_5_length: PositiveInt = 5
    ema_9_length: PositiveInt = 9
    ema_13_length: PositiveInt = 13
    ema_21_length: PositiveInt = 21
    ema_34_length: PositiveInt = 34
    rsi_length: PositiveInt = 14
    stoch_length: PositiveInt = 14
    stoch_smooth: PositiveInt = 3
    rsi_long_max: PositiveFloat = 70.0
    rsi_long_min: PositiveFloat = 40.0
    rsi_short_min: PositiveFloat = 30.0
    rsi_short_max: PositiveFloat = 60.0
    stoch_long_max: PositiveFloat = 80.0
    stoch_short_min: PositiveFloat = 20.0
    stoch_exit_long: PositiveFloat = 95.0
    stoch_exit_short: PositiveFloat = 5.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaRsiStochComboFlip(Strategy):
    """Stacked EMA trend with RSI and Stochastic entry/exit combo flip.

    FMZ index 3948 (Multi-Indicator-Combo-Trading-Strategy.md).
    Long when EMA5>9>13>21>34, RSI between 40-70, Stoch K<80; short mirrored.
    Exit on EMA13 vs EMA34 cross, RSI extreme, or Stoch extreme. Source ``period: 3d``
    → ``3-DAY-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite entry closes the open position reduce-only first
    and defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders. The added ``stop_loss_pct`` loss exit (not in the source) closes
    reduce-only when a completed bar breaches the percentage from the actual average entry
    price, then latches (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: EmaRsiStochComboFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema5 = ExponentialMovingAverage(int(config.ema_5_length))
        self._ema9 = ExponentialMovingAverage(int(config.ema_9_length))
        self._ema13 = ExponentialMovingAverage(int(config.ema_13_length))
        self._ema21 = ExponentialMovingAverage(int(config.ema_21_length))
        self._ema34 = ExponentialMovingAverage(int(config.ema_34_length))
        self._rsi_up = 0.0
        self._rsi_down = 0.0
        self._rsi_prev: float | None = None
        self._rsi_count = 0
        self._rsi_val = 50.0
        self._rsi_initialized = False
        self._stoch_k_hist: list[float] = []
        self._k_fast = 50.0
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

        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None:
            return
        long_entry, short_entry, exit_long, exit_short = signals
        if (exit_long and is_long) or (exit_short and is_short):
            # Signal exit; the close is pending, so the source's entry gate skips this bar.
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if self._has_pending():
            return
        if long_entry and not is_long:
            side = OrderSide.BUY
        elif short_entry and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Loss exit from the actual average fill; rebuilt from the cache after a restart."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._ema5.update_raw(close)
        self._ema9.update_raw(close)
        self._ema13.update_raw(close)
        self._ema21.update_raw(close)
        self._ema34.update_raw(close)
        self._update_rsi(close)
        self._update_stoch(high, low, close)
        if not (
            self._ema5.initialized
            and self._ema9.initialized
            and self._ema13.initialized
            and self._ema21.initialized
            and self._ema34.initialized
            and self._rsi_initialized
            and len(self._stoch_k_hist) >= int(self.config.stoch_length)
        ):
            return None

        e5 = float(self._ema5.value)
        e9 = float(self._ema9.value)
        e13 = float(self._ema13.value)
        e21 = float(self._ema21.value)
        e34 = float(self._ema34.value)
        rsi = self._rsi_val
        k = self._k_fast

        long_stack = e5 > e9 > e13 > e21 > e34
        short_stack = e5 < e9 < e13 < e21 < e34
        long_rsi = rsi < float(self.config.rsi_long_max) and rsi > float(self.config.rsi_long_min)
        short_rsi = rsi > float(self.config.rsi_short_min) and rsi < float(self.config.rsi_short_max)
        long_stoch = k < float(self.config.stoch_long_max)
        short_stoch = k > float(self.config.stoch_short_min)
        exit_long_ema = e13 < e34
        exit_short_ema = e13 > e34
        exit_long_rsi = rsi > float(self.config.rsi_long_max)
        exit_short_rsi = rsi < float(self.config.rsi_short_min)
        exit_long_stoch = k > float(self.config.stoch_exit_long)
        exit_short_stoch = k < float(self.config.stoch_exit_short)

        long_entry = trade and long_stack and long_rsi and long_stoch
        short_entry = trade and short_stack and short_rsi and short_stoch
        exit_long = trade and (exit_long_ema or exit_long_rsi or exit_long_stoch)
        exit_short = trade and (exit_short_ema or exit_short_rsi or exit_short_stoch)
        if not trade:
            return False, False, False, False
        return long_entry, short_entry, exit_long, exit_short

    def _update_rsi(self, close: float) -> None:
        if self._rsi_prev is None:
            self._rsi_prev = close
            return
        change = close - self._rsi_prev
        self._rsi_prev = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        period = int(self.config.rsi_length)
        self._rsi_count += 1
        if self._rsi_count <= period:
            self._rsi_up += gain
            self._rsi_down += loss
            if self._rsi_count == period:
                self._rsi_up /= period
                self._rsi_down /= period
                self._rsi_initialized = True
                self._set_rsi()
            return
        self._rsi_up = (self._rsi_up * (period - 1) + gain) / period
        self._rsi_down = (self._rsi_down * (period - 1) + loss) / period
        self._rsi_initialized = True
        self._set_rsi()

    def _set_rsi(self) -> None:
        if self._rsi_down == 0.0:
            self._rsi_val = 100.0
        elif self._rsi_up == 0.0:
            self._rsi_val = 0.0
        else:
            rs = self._rsi_up / self._rsi_down
            self._rsi_val = 100.0 - 100.0 / (1.0 + rs)

    def _update_stoch(self, high: float, low: float, close: float) -> None:
        length = int(self.config.stoch_length)
        self._stoch_k_hist.append((high, low, close))
        if len(self._stoch_k_hist) > length:
            self._stoch_k_hist = self._stoch_k_hist[-length:]
        if len(self._stoch_k_hist) < length:
            return
        highs = [h for h, _, _ in self._stoch_k_hist]
        lows = [l for _, l, _ in self._stoch_k_hist]
        hh = max(highs)
        ll = min(lows)
        if hh == ll:
            raw_k = 50.0
        else:
            raw_k = 100.0 * (close - ll) / (hh - ll)
        smooth = int(self.config.stoch_smooth)
        if smooth <= 1:
            self._k_fast = raw_k
        else:
            self._k_fast = (self._k_fast * (smooth - 1) + raw_k) / smooth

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
        self._ema5.reset()
        self._ema9.reset()
        self._ema13.reset()
        self._ema21.reset()
        self._ema34.reset()
        self._rsi_up = 0.0
        self._rsi_down = 0.0
        self._rsi_prev = None
        self._rsi_count = 0
        self._rsi_val = 50.0
        self._rsi_initialized = False
        self._stoch_k_hist.clear()
        self._k_fast = 50.0
        self._exit_pending = False
        self._deferred_entry = None
