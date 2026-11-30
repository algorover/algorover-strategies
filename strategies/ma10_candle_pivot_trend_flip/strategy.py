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
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from strategies.ma10_candle_pivot_trend_flip.patterns import (
    OhlcBar,
    is_bearish_engulfing,
    is_bearish_pattern,
    is_bullish_engulfing,
    is_bullish_pattern,
    is_doji,
    pivot_r1_s1,
)

STRATEGY_SLUG = "ma10-candle-pivot-trend-flip"


class Ma10CandlePivotTrendFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_period: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 2.0
    warmup_days: PositiveInt = 45
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Ma10CandlePivotTrendFlip(Strategy):
    """SMA trend filter with candlestick patterns and pivot R1/S1 entries.

    FMZ index 5450 (Trend-Following-Strategy-with-Moving-Average-and-Candlestick-Patterns.md).
    Pine long when ``close > sma(10)`` and bullish pattern and ``close > r1``; exit long on
    bearish engulfing, doji, or ``close < s1``. Short mirror below SMA with bearish pattern and
    ``close < s1``. Long-only ``strategy.exit`` stop at ``avg_price * (1 - 2%)``. Trailing stop
    inputs are declared but unused in source. Source ``period: 3h`` → ``1-HOUR-LAST-EXTERNAL``
    (Binance no 3h); ``ma_period`` scaled 3h→1h (×3: 10 → 30). Review 2026-08-21: rescale TF
    lengths; fix ``is_tweezer_top`` / ``is_dark_cloud_cover`` in ``patterns.py``.

    Managed runtime contract: one position, entries only when flat with no pending
    orders; openings go only through the shared capital-fraction decision with the
    Runtime exposure snapshot (replaces balance-based sizing). The source long stop at
    ``avg_price * (1 - stop_loss_pct)`` is measured from the actual average fill on
    completed bar lows and now mirrors to shorts (the source had no short loss exit). A
    net position without a strategy position record is closed. Every exit (stop or
    pattern exit) latches: cancel open orders, keep closing reduce-only until actually
    flat with nothing pending; no entry is opened on a bar that is still exiting.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, actual-fill stop for both
    sides and exit latch.
    """

    def __init__(self, config: Ma10CandlePivotTrendFlipConfig) -> None:
        super().__init__(config)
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
        self._bars: deque[OhlcBar] = deque(maxlen=6)
        self._highs: deque[float] = deque(maxlen=20)
        self._ma = SimpleMovingAverage(int(config.ma_period))
        self._prev_bar: OhlcBar | None = None
        self._exit_pending = False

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
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        signal_exit = signals is not None and (
            (is_long and signals["exit_long"]) or (is_short and signals["exit_short"])
        )
        if self._exit_pending or stop_hit or signal_exit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return

        if signals["enter_long"] and not is_long and not is_short:
            self._enter(OrderSide.BUY, close)
        elif signals["enter_short"] and not is_short and not is_long:
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        ohlc = OhlcBar(
            open=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )
        self._bars.append(ohlc)
        self._highs.append(ohlc.high)
        self._ma.update_raw(ohlc.close)

        prev = self._prev_bar
        r1 = s1 = None
        if prev is not None:
            r1, s1 = pivot_r1_s1(prev)

        if not self._ma.initialized or prev is None or r1 is None or s1 is None:
            self._prev_bar = ohlc
            return None

        bars = list(self._bars)
        highs = list(self._highs)
        ma_val = float(self._ma.value)
        uptrend = ohlc.close > ma_val
        downtrend = ohlc.close < ma_val
        bullish = is_bullish_pattern(bars)
        bearish = is_bearish_pattern(bars, highs)
        bear_engulf = is_bearish_engulfing(bars)
        bull_engulf = is_bullish_engulfing(bars)
        doji = is_doji(ohlc)

        enter_long = uptrend and bullish and ohlc.close > r1
        exit_long = uptrend and (bear_engulf or doji or ohlc.close < s1)
        enter_short = downtrend and bearish and ohlc.close < s1
        exit_short = downtrend and (bull_engulf or doji or ohlc.close > r1)

        self._prev_bar = ohlc
        if not trade:
            return None
        return {
            "enter_long": enter_long,
            "exit_long": exit_long,
            "enter_short": enter_short,
            "exit_short": exit_short,
        }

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

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average fill; restart-safe (read from cache)."""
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
        # Compare scaled by 100 so an exact touch of the percent level is not missed.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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
        self._bars.clear()
        self._highs.clear()
        self._ma.reset()
        self._prev_bar = None
        self._exit_pending = False
