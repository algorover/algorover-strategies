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
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "stoch-candle-reversal-bracket"


class StochCandleReversalBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_length: PositiveInt = 1
    profit_atr_mult: PositiveFloat = 1.5
    stop_atr_mult: PositiveFloat = 1.0
    trend_length: PositiveInt = 2
    reversal_threshold: PositiveFloat = 80.0
    smooth_period: PositiveInt = 1
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class StochCandleReversalBracket(Strategy):
    """Stochastic zone filter plus candlestick reversal patterns with ATR bracket.

    FMZ index 3692 (Automated-Market-Reversal-Trading-Strategy-Based-on-Stochastic-Indicator-and-Candlestick-Patterns.md).
    Bullish hammer/engulf/tweezer patterns in oversold zone; bearish star/hang/engulf in
    overbought zone. Source ``period: 2m`` unsupported on Binance → ``1-HOUR-LAST-EXTERNAL``;
    bar-count inputs rescaled by ``2/60`` (``atr/smooth`` → 1; ``trend`` → 2 because Pine
    ``minval=2`` and length 1 leaves ``kTrend`` stuck at 50). Pattern toggles kept on.
    2026-08-17 review: ``trend_length`` 1 → 2 — zones never armed at ``kTrend==50``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). A
    reversal (or a signal on the bar a take-profit closes) closes reduce-only first and
    opens the new side only in ``on_position_closed`` once the account is flat with no
    pending orders. The source ATR stop now cancels open orders and latches reduce-only
    closes until flat with nothing pending; an open position without a recorded stop or
    strategy position record (for example after a restart) is closed the same way.
    """

    def __init__(self, config: StochCandleReversalBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if config.stop_atr_mult < 0.1:
            raise ValueError("stop_atr_mult must be >= 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._atr = AverageTrueRange(int(config.atr_length))
        self._closes: deque[float] = deque(maxlen=int(config.trend_length))
        self._smooth_k = 0.0
        self._prev_bar: Bar | None = None
        self._prev_bull_zone = False
        self._prev_bear_zone = False
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._tick = 0.01
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self._tick = float(self.instrument.price_increment)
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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            self._stop_price = self._take_profit_price = 0.0
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        take_profit = in_position and self._take_profit_hit(high, low, is_long=is_long)
        side = None
        if self._atr.initialized and not self._has_pending():
            if long_sig and not is_long:
                side = OrderSide.BUY
            elif short_sig and not is_short:
                side = OrderSide.SELL
        if side is not None:
            atr_val = float(self._atr.value)
            if side == OrderSide.BUY:
                self._stop_price = close - atr_val * float(self.config.stop_atr_mult)
                self._take_profit_price = close + atr_val * float(self.config.profit_atr_mult)
            else:
                self._stop_price = close + atr_val * float(self.config.stop_atr_mult)
                self._take_profit_price = close - atr_val * float(self.config.profit_atr_mult)
        elif take_profit:
            self._stop_price = self._take_profit_price = 0.0
        if take_profit or (side is not None and in_position):
            # Close reduce-only first; a new side opens only once actually flat.
            if side is not None:
                self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        if side is not None:
            self._enter(side, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        self._atr.update_raw(bar.high.as_double(), bar.low.as_double(), close)
        self._closes.append(close)
        if len(self._closes) < int(self.config.trend_length):
            self._prev_bar = bar
            return False, False
        hh = max(self._closes)
        ll = min(self._closes)
        k_trend = 50.0 if hh <= ll else 100.0 * (close - ll) / (hh - ll)
        alpha = 2.0 / (float(self.config.smooth_period) + 1.0)
        if k_trend > 50.0:
            self._smooth_k += (100.0 - self._smooth_k) * alpha
        elif k_trend < 50.0:
            self._smooth_k += (0.0 - self._smooth_k) * alpha
        else:
            self._smooth_k = k_trend

        thresh = float(self.config.reversal_threshold)
        bull_zone = k_trend >= thresh and self._smooth_k >= thresh
        bear_zone = k_trend <= (100.0 - thresh) and self._smooth_k <= (100.0 - thresh)

        long_sig = short_sig = False
        if trade and self._prev_bar is not None:
            long_sig, short_sig = self._patterns(
                bar,
                self._prev_bar,
                bull_zone,
                bear_zone,
                self._prev_bull_zone,
                self._prev_bear_zone,
            )
        self._prev_bull_zone = bull_zone
        self._prev_bear_zone = bear_zone
        self._prev_bar = bar
        return long_sig, short_sig

    def _patterns(
        self,
        bar: Bar,
        prev: Bar,
        bull_zone: bool,
        bear_zone: bool,
        prev_bull_zone: bool,
        prev_bear_zone: bool,
    ) -> tuple[bool, bool]:
        open_ = bar.open.as_double()
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_open = prev.open.as_double()
        prev_close = prev.close.as_double()
        prev_high = prev.high.as_double()
        prev_low = prev.low.as_double()

        full_range = high - low
        if full_range <= 0.0:
            return False, False

        candle_top = max(open_, close)
        candle_bot = min(open_, close)
        body_size = candle_top - candle_bot
        upper_wick_p = ((high - candle_top) / full_range) * 100.0
        lower_wick_p = ((candle_bot - low) / full_range) * 100.0
        body_p = (body_size / full_range) * 100.0
        is_doji = abs(self._round_tick(close) - self._round_tick(open_)) <= self._tick

        prev_top = max(prev_open, prev_close)
        prev_bot = min(prev_open, prev_close)
        prev_body = prev_top - prev_bot

        red = close < open_
        green = close > open_
        prev_red = prev_close < prev_open
        prev_green = prev_close > prev_open

        hammer = (
            lower_wick_p > (body_p * 2.0)
            and body_p < 50.0
            and upper_wick_p < 2.0
            and not is_doji
            and bear_zone
        )
        inv_hammer = (
            upper_wick_p > (body_p * 2.0)
            and body_p < 50.0
            and lower_wick_p < 2.0
            and not is_doji
            and bear_zone
        )
        bull_engulf = (
            prev_red
            and green
            and prev_body > 0.0
            and body_size > (prev_body / 2.0)
            and open_ < prev_close
            and candle_top > prev_top
            and prev_bear_zone
        )
        tweezer_bot = (
            abs(self._round_tick(low) - self._round_tick(prev_low)) <= self._tick
            and green
            and prev_red
            and prev_bear_zone
        )

        shoot_star = (
            upper_wick_p > (body_p * 2.0)
            and body_p < 50.0
            and lower_wick_p < 2.0
            and not is_doji
            and bull_zone
        )
        hang_man = (
            lower_wick_p > (body_p * 2.0)
            and body_p < 50.0
            and upper_wick_p < 2.0
            and not is_doji
            and bull_zone
        )
        bear_engulf = (
            prev_green
            and red
            and prev_body > 0.0
            and body_size > (prev_body / 2.0)
            and open_ > prev_close
            and candle_bot < prev_bot
            and prev_bull_zone
        )
        tweezer_top = (
            abs(self._round_tick(high) - self._round_tick(prev_high)) <= self._tick
            and red
            and prev_green
            and prev_bull_zone
        )

        long_sig = hammer or inv_hammer or bull_engulf or tweezer_bot
        short_sig = shoot_star or hang_man or bear_engulf or tweezer_top
        return long_sig, short_sig

    def _round_tick(self, price: float) -> float:
        step = self._tick
        return round(price / step) * step

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Source ATR stop recorded at entry; restart-safe fallback."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if self._stop_price <= 0.0 or not positions:
            # No recorded stop or no strategy position record: exit rather than hold unprotected.
            return True
        if is_long:
            return low <= self._stop_price
        return high >= self._stop_price

    def _take_profit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        if self._take_profit_price <= 0.0:
            return False
        if is_long:
            return high >= self._take_profit_price
        return low <= self._take_profit_price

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
        qty = self._qty(price)
        if qty is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=qty,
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
        self._atr.reset()
        self._closes.clear()
        self._smooth_k = 0.0
        self._prev_bar = None
        self._prev_bull_zone = False
        self._prev_bear_zone = False
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
