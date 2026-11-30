from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import (
    AverageTrueRange,
    ExponentialMovingAverage,
    MovingAverageType,
    RelativeStrengthIndex,
    SimpleMovingAverage,
)
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "mtf-sma-score-rsi-macd-atr-bracket-flip"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


class _Macd:
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self.fast = ExponentialMovingAverage(fast)
        self.slow = ExponentialMovingAverage(slow)
        self.signal = ExponentialMovingAverage(signal)
        self.line = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    def update_raw(self, close: float) -> None:
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        if not self.fast.initialized or not self.slow.initialized:
            return
        self.line = float(self.fast.value) - float(self.slow.value)
        self.signal.update_raw(self.line)

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.line = 0.0


class MtfSmaScoreRsiMacdAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf1_bar_spec: str = "4-HOUR-LAST-EXTERNAL"
    htf2_bar_spec: str = "1-DAY-LAST-EXTERNAL"
    fast_sma_length: PositiveInt = 50
    slow_sma_length: PositiveInt = 200
    score_threshold: PositiveInt = 3
    rsi_period: PositiveInt = 14
    rsi_midline: PositiveFloat = 50.0
    atr_period: PositiveInt = 14
    stop_atr_mult: PositiveFloat = 2.0
    first_tp_atr_mult: PositiveFloat = 1.0
    second_tp_atr_mult: PositiveFloat = 3.0
    trail_atr_mult: PositiveFloat = 10.0
    first_take_profit_fraction: PositiveFloat = 0.5
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfSmaScoreRsiMacdAtrBracketFlip(Strategy):
    """MTF SMA score with RSI/MACD confirmation and staged ATR brackets.

    FMZ index 4094 (Multi-Timeframe-Trend-Following-and-Momentum-Confirmation-Quantitative-Trading-Strategy.md).
    Score H1×1 + H4×2 + D×3 from SMA50/200 alignment; enter long when score≥3 with
    close>fast H1 SMA, RSI>50, MACD>signal; short when score≤-3 symmetrically.
    Exit: 2×ATR stop; 50% at 1×ATR; remainder 3×ATR target with 10×ATR ratchet trail.
    Source chart 1m with security 60/240/D → signal ``1-HOUR`` + ``4-HOUR`` + ``1-DAY``.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). An opposite signal closes reduce-only first
    and opens only in ``on_position_closed`` once flat with nothing pending; brackets are
    seeded only for a submitted entry. The entry-fixed ATR stop is the loss exit and
    latches until flat with nothing pending. After a restart without bracket state the
    entry ATR is unknown, so the position is closed; a net position without a strategy
    position record is also closed. Signal logic is unchanged, including the native 0-1
    RSI value compared with ``rsi_midline``.
    """

    def __init__(self, config: MtfSmaScoreRsiMacdAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.fast_sma_length >= config.slow_sma_length:
            raise ValueError("fast_sma_length must be less than slow_sma_length")
        if not 0.0 < config.first_take_profit_fraction < 1.0:
            raise ValueError("first_take_profit_fraction must be in (0, 1)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.htf1_bar_type = _derive_bar_type(config.instrument_id, config.htf1_bar_spec)
        self.htf2_bar_type = _derive_bar_type(config.instrument_id, config.htf2_bar_spec)
        fl = int(config.fast_sma_length)
        sl = int(config.slow_sma_length)
        self._fast_h1 = SimpleMovingAverage(fl)
        self._slow_h1 = SimpleMovingAverage(sl)
        self._fast_h4 = SimpleMovingAverage(fl)
        self._slow_h4 = SimpleMovingAverage(sl)
        self._fast_d = SimpleMovingAverage(fl)
        self._slow_d = SimpleMovingAverage(sl)
        self._rsi = RelativeStrengthIndex(int(config.rsi_period), ma_type=MovingAverageType.WILDER)
        self._macd = _Macd(12, 26, 9)
        self._atr = AverageTrueRange(int(config.atr_period), ma_type=MovingAverageType.WILDER)
        self._score_h4 = 0
        self._score_d = 0
        self._stop_price = 0.0
        self._tp1_price = 0.0
        self._tp2_price = 0.0
        self._trail_stop = 0.0
        self._first_partial_done = False
        self._side = 0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        for bar_type in (self.signal_bar_type, self.htf1_bar_type, self.htf2_bar_type):
            self.request_bars(bar_type, start=start)
            self.subscribe_bars(bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.htf1_bar_type:
            self._advance_htf1(data)
        elif data.bar_type == self.htf2_bar_type:
            self._advance_htf2(data)
        elif data.bar_type == self.signal_bar_type:
            self._advance_signal(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.htf1_bar_type:
            self._advance_htf1(bar)
            return
        if bar.bar_type == self.htf2_bar_type:
            self._advance_htf2(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return

        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(high, low, is_long=is_long)
        if in_position and not risk_hit and not self._exit_pending:
            self._manage_brackets(high=high, low=low, is_long=is_long)
            is_long = self.portfolio.is_net_long(trade_id)
            is_short = self.portfolio.is_net_short(trade_id)

        signals = self._advance_signal(bar, trade=True)
        if self._exit_pending or risk_hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return

        close = bar.close.as_double()
        if signals["long"] and not is_long:
            if is_short:
                self._clear_brackets()
                self._flip(OrderSide.BUY, close)
            else:
                self._open(OrderSide.BUY, close)
        elif signals["short"] and not is_short:
            if is_long:
                self._clear_brackets()
                self._flip(OrderSide.SELL, close)
            else:
                self._open(OrderSide.SELL, close)

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._stop_price <= 0.0:
            # Restart without bracket state: the entry ATR is unknown, so close.
            return True
        if is_long:
            return low <= self._stop_price
        return high >= self._stop_price

    def _open(self, side: OrderSide, close: float) -> None:
        if self._enter(side, close):
            self._seed_brackets(side, close)

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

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
        self._open(side, price)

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

    def _score(self) -> int | None:
        if not (
            self._fast_h1.initialized
            and self._slow_h1.initialized
            and self._fast_h4.initialized
            and self._slow_h4.initialized
            and self._fast_d.initialized
            and self._slow_d.initialized
        ):
            return None
        h1 = 1 if float(self._fast_h1.value) > float(self._slow_h1.value) else -1
        return h1 + self._score_h4 + self._score_d

    def _advance_htf1(self, bar: Bar) -> None:
        c = bar.close.as_double()
        self._fast_h4.update_raw(c)
        self._slow_h4.update_raw(c)
        if self._fast_h4.initialized and self._slow_h4.initialized:
            self._score_h4 = 2 if float(self._fast_h4.value) > float(self._slow_h4.value) else -2

    def _advance_htf2(self, bar: Bar) -> None:
        c = bar.close.as_double()
        self._fast_d.update_raw(c)
        self._slow_d.update_raw(c)
        if self._fast_d.initialized and self._slow_d.initialized:
            self._score_d = 3 if float(self._fast_d.value) > float(self._slow_d.value) else -3

    def _advance_signal(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        c = bar.close.as_double()
        h = bar.high.as_double()
        l = bar.low.as_double()
        self._fast_h1.update_raw(c)
        self._slow_h1.update_raw(c)
        self._rsi.update_raw(c)
        self._macd.update_raw(c)
        self._atr.update_raw(h, l, c)
        score = self._score()
        if score is None or not self._rsi.initialized or not self._macd.initialized:
            return None
        fast_h1 = float(self._fast_h1.value)
        rsi = float(self._rsi.value)
        macd_line = self._macd.line
        macd_sig = float(self._macd.signal.value) if self._macd.signal.initialized else 0.0
        thr = int(self.config.score_threshold)
        long_sig = (
            score >= thr
            and c > fast_h1
            and rsi > float(self.config.rsi_midline)
            and macd_line > macd_sig
        )
        short_sig = (
            score <= -thr
            and c < fast_h1
            and rsi < float(self.config.rsi_midline)
            and macd_line < macd_sig
        )
        if not trade:
            return None
        return {"long": long_sig, "short": short_sig}

    def _seed_brackets(self, side: OrderSide, close: float) -> None:
        if not self._atr.initialized:
            return
        atr = float(self._atr.value)
        sl_mult = float(self.config.stop_atr_mult)
        tp1_mult = float(self.config.first_tp_atr_mult)
        tp2_mult = float(self.config.second_tp_atr_mult)
        if side == OrderSide.BUY:
            self._side = 1
            self._stop_price = close - sl_mult * atr
            self._tp1_price = close + tp1_mult * atr
            self._tp2_price = close + tp2_mult * atr
            self._trail_stop = close - float(self.config.trail_atr_mult) * atr
        else:
            self._side = -1
            self._stop_price = close + sl_mult * atr
            self._tp1_price = close - tp1_mult * atr
            self._tp2_price = close - tp2_mult * atr
            self._trail_stop = close + float(self.config.trail_atr_mult) * atr
        self._first_partial_done = False

    def _manage_brackets(self, *, high: float, low: float, is_long: bool) -> None:
        if self._stop_price <= 0.0:
            return
        if is_long:
            if low <= self._stop_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()
                return
            if not self._first_partial_done and high >= self._tp1_price:
                self._partial_close()
                self._first_partial_done = True
            if self._first_partial_done:
                self._trail_stop = max(self._trail_stop, high - float(self.config.trail_atr_mult) * float(self._atr.value))
                if high >= self._tp2_price or low <= self._trail_stop:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    self._clear_brackets()
        else:
            if high >= self._stop_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()
                return
            if not self._first_partial_done and low <= self._tp1_price:
                self._partial_close()
                self._first_partial_done = True
            if self._first_partial_done:
                self._trail_stop = min(self._trail_stop, low + float(self.config.trail_atr_mult) * float(self._atr.value))
                if low <= self._tp2_price or high >= self._trail_stop:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    self._clear_brackets()

    def _partial_close(self) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions or self.instrument is None:
            return
        qty = positions[0].quantity.as_double() * float(self.config.first_take_profit_fraction)
        partial = self.instrument.make_qty(qty, round_down=True)
        if partial.as_double() <= 0.0:
            return
        side = OrderSide.SELL if positions[0].is_long else OrderSide.BUY
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=partial,
                reduce_only=True,
            )
        )

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._tp1_price = 0.0
        self._tp2_price = 0.0
        self._trail_stop = 0.0
        self._first_partial_done = False
        self._side = 0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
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
        for bar_type in (self.signal_bar_type, self.htf1_bar_type, self.htf2_bar_type):
            self.unsubscribe_bars(bar_type)

    def on_reset(self) -> None:
        for sma in (
            self._fast_h1,
            self._slow_h1,
            self._fast_h4,
            self._slow_h4,
            self._fast_d,
            self._slow_d,
        ):
            sma.reset()
        self._rsi.reset()
        self._macd.reset()
        self._atr.reset()
        self._score_h4 = 0
        self._score_d = 0
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
