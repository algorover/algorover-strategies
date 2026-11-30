from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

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

STRATEGY_SLUG = "macdbb-ssl-vsf-trend-bracket-flip"


class MacdbbSslVsfTrendBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    macd_bb_length: PositiveInt = 10
    macd_bb_dev: PositiveFloat = 1.0
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    macd_lookback_bars: PositiveInt = 1
    ssl_baseline_length: PositiveInt = 30
    keltner_mult: PositiveFloat = 0.2
    ssl_pullback_bars: PositiveInt = 4
    vsf_lookback: PositiveInt = 20
    vsf_strength_threshold: PositiveFloat = 50.0
    stop_loss_pct: PositiveFloat = 0.02
    take_profit_pct: PositiveFloat = 0.01
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MacdbbSslVsfTrendBracketFlip(Strategy):
    """MACD-BB continuation with SSL Hybrid baseline pullback and VSF volume filter.

    FMZ index 4009 (Multi-indicator-Trend-Following-Strategy.md). Long when SSL baseline
    is bullish with confirmed pullback, MACD-BB continuation above zero, and buyer volume
    strength above 50%; short mirrored. Percent stop 2% / first take-profit 1% at entry.
    Source chart ``5 min`` → ``5-MINUTE-LAST-EXTERNAL``. SSL Hybrid uses EMA baseline
    (30) and Keltner color bands; JMA/SSL2 plot-only legs omitted from entry gates.
    VSF uses rolling bar-range weighted volume (crypto has no session open).

    Managed runtime contract: openings go only through the shared capital-fraction
    decision with the Runtime exposure snapshot, only when flat with no pending
    orders. A reversal closes reduce-only first and opens the new side only after
    the old position is closed (``on_position_closed``). A bracket hit cancels open
    orders and closes reduce-only, latched until actually flat with nothing pending.
    After a restart the bracket (price fractions) is rebuilt from the actual average
    fill (``avg_px_open``); a net position without a strategy position record is
    closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, deferred reversal,
    exit latch and restart bracket rebuild.
    """

    def __init__(self, config: MacdbbSslVsfTrendBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct is a price fraction: at least 0.001 and below 1")
        if config.take_profit_pct >= 1.0:
            raise ValueError("take_profit_pct is a price fraction below 1")
        cap = max(int(config.macd_slow), int(config.ssl_baseline_length), int(config.vsf_lookback)) + 10
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow))
        self._macd_hist: deque[float] = deque(maxlen=cap)
        self._macd_lime: deque[bool] = deque(maxlen=int(config.macd_lookback_bars) + 2)
        self._baseline = ExponentialMovingAverage(int(config.ssl_baseline_length))
        self._range_ema = ExponentialMovingAverage(int(config.ssl_baseline_length))
        self._atr = AverageTrueRange(14, ma_type=MovingAverageType.WILDER)
        self._color_states: deque[int] = deque(maxlen=int(config.ssl_pullback_bars) + 1)
        self._vsf_bars: deque[tuple[float, float, float, float]] = deque(maxlen=int(config.vsf_lookback))
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._bracket_side: OrderSide | None = None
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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        exit_now = self._exit_pending or (
            in_position and self._exit_due(high, low, is_long=is_long)
        )
        if exit_now:
            self._clear_bracket()
            if self._latch_exit(in_position):
                self._advance(bar, trade=False)
                return
            is_long = is_short = False
        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return
        close = bar.close.as_double()
        if signals["long"] and not is_long:
            self._open_or_defer(OrderSide.BUY, close, reverse=is_short)
        elif signals["short"] and not is_short:
            self._open_or_defer(OrderSide.SELL, close, reverse=is_long)

    def _open_or_defer(self, side: OrderSide, price: float, *, reverse: bool) -> None:
        if reverse:
            # Close the opposite position first; open only once actually flat.
            self._clear_bracket()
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _avg_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _exit_due(self, high: float, low: float, *, is_long: bool) -> bool:
        """Bracket check of the held side; fails closed without a strategy position record."""
        entry = self._avg_entry()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        side = OrderSide.BUY if is_long else OrderSide.SELL
        if self._bracket_side != side:
            # Restart (bracket state lost): rebuild the preset bracket from the actual fill.
            self._arm_bracket(entry, long=is_long)
        return self._bracket_hit(long=is_long, high=high, low=low)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        self._baseline.update_raw(close)
        self._atr.update_raw(high, low, close)
        tr = max(high - low, abs(high - close), abs(low - close))
        self._range_ema.update_raw(tr)
        if not all(x.initialized for x in (self._macd_fast, self._macd_slow, self._baseline, self._range_ema, self._atr)):
            return None

        macd = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_hist.append(macd)
        bb_len = int(self.config.macd_bb_length)
        if len(self._macd_hist) < bb_len:
            return None
        hist = list(self._macd_hist)[-bb_len:]
        basis = sum(hist) / bb_len
        dev = sqrt(sum((x - basis) ** 2 for x in hist) / bb_len)
        upper = basis + float(self.config.macd_bb_dev) * dev
        is_lime = macd >= upper
        self._macd_lime.append(is_lime)

        bbmc = float(self._baseline.value)
        upperk = bbmc + float(self._range_ema.value) * float(self.config.keltner_mult)
        lowerk = bbmc - float(self._range_ema.value) * float(self.config.keltner_mult)
        if close > upperk:
            color = 1
        elif close < lowerk:
            color = -1
        else:
            color = 0
        self._color_states.append(color)

        self._vsf_bars.append((high, low, close, volume))
        buyer_pct, seller_pct = self._volume_strength()

        lookback = int(self.config.macd_lookback_bars)
        macd_long = macd_short = False
        if len(self._macd_lime) >= lookback + 1:
            macd_long = is_lime and macd > 0.0 and self._prior_macd_red_above_zero(lookback)
            macd_short = (not is_lime) and macd < 0.0 and self._prior_macd_lime_below_zero(lookback)

        ssl_long = ssl_short = False
        if len(self._color_states) >= 1:
            ssl_long1 = close > bbmc and color == 1
            ssl_short1 = close < bbmc and color == -1
            ssl_long2 = color == 1 and self._prior_color_in((-1, 0))
            ssl_short2 = color == -1 and self._prior_color_in((1, 0))
            ssl_long = ssl_long1 and ssl_long2
            ssl_short = ssl_short1 and ssl_short2

        vsf_long = buyer_pct > float(self.config.vsf_strength_threshold)
        vsf_short = seller_pct > float(self.config.vsf_strength_threshold)

        result = {
            "long": ssl_long and vsf_long and macd_long,
            "short": ssl_short and vsf_short and macd_short,
        }
        if not trade:
            return result
        return result

    def _prior_macd_red_above_zero(self, lookback: int) -> bool:
        if len(self._macd_lime) < lookback + 1 or len(self._macd_hist) < lookback + 1:
            return False
        for i in range(1, lookback + 1):
            idx = -1 - i
            if self._macd_hist[idx] > 0.0 and not self._macd_lime[idx]:
                return True
        return False

    def _prior_macd_lime_below_zero(self, lookback: int) -> bool:
        if len(self._macd_lime) < lookback + 1 or len(self._macd_hist) < lookback + 1:
            return False
        for i in range(1, lookback + 1):
            idx = -1 - i
            if self._macd_hist[idx] < 0.0 and self._macd_lime[idx]:
                return True
        return False

    def _prior_color_in(self, states: tuple[int, ...]) -> bool:
        if len(self._color_states) < 2:
            return False
        for c in list(self._color_states)[:-1][-int(self.config.ssl_pullback_bars) :]:
            if c in states:
                return True
        return False

    def _volume_strength(self) -> tuple[float, float]:
        if not self._vsf_bars:
            return 0.0, 0.0
        buy_vol = sell_vol = 0.0
        for high, low, close, vol in self._vsf_bars:
            span = high - low
            if span <= 0.0:
                continue
            positive = close - low
            negative = high - close
            buy_vol += vol * positive / span
            sell_vol += vol * negative / span
        total = buy_vol + sell_vol
        if total <= 0.0:
            return 0.0, 0.0
        return 100.0 * buy_vol / total, 100.0 * sell_vol / total

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _arm_bracket(self, entry: float, *, long: bool) -> None:
        sl = float(self.config.stop_loss_pct)
        tp = float(self.config.take_profit_pct)
        if long:
            self._stop_price = entry * (1.0 - sl)
            self._take_profit_price = entry * (1.0 + tp)
        else:
            self._stop_price = entry * (1.0 + sl)
            self._take_profit_price = entry * (1.0 - tp)
        self._bracket_side = OrderSide.BUY if long else OrderSide.SELL

    def _clear_bracket(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._bracket_side = None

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
        # Bracket levels anchor at the signal close of the submitted entry, as in the source.
        self._arm_bracket(price, long=side == OrderSide.BUY)

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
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
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity


    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._macd_hist.clear()
        self._macd_lime.clear()
        self._color_states.clear()
        self._vsf_bars.clear()
        self._clear_bracket()
        self._bracket_side = None
        self._exit_pending = False
        self._deferred_entry = None
