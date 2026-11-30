from __future__ import annotations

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


STRATEGY_SLUG = "mtf-ema-ma-rsi-confluence-flip"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class MtfEmaMaRsiConfluenceFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf_bar_spec: str = "4-HOUR-LAST-EXTERNAL"
    ema_short_length: PositiveInt = 13
    ema_long_length: PositiveInt = 62
    ma_length: PositiveInt = 200
    rsi_slow_length: PositiveInt = 28
    rsi_fast_length: PositiveInt = 7
    rsi_overbought: PositiveInt = 70
    rsi_oversold: PositiveInt = 30
    volume_ma_length: PositiveInt = 20
    use_atr_exits: bool = True
    atr_multiplier: PositiveFloat = 2.0
    atr_length: PositiveInt = 14
    use_stop_loss: bool = True
    stop_loss_pct: PositiveFloat = 0.02
    use_take_profit: bool = True
    take_profit_pct: PositiveFloat = 0.04
    use_trailing_stop: bool = True
    trailing_pct: PositiveFloat = 0.015
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfEmaMaRsiConfluenceFlip(Strategy):
    """15m EMA/MA/RSI entries with 4h confluence and layered exits.

    FMZ index 4032 (Multi-Timeframe-Momentum-Convergence-Trading-System-Integrating-EMA-MA-RSI-for-Quantitative-Market-Analysis.md).
    Long when entry and confluence TFs align bullish with EMA cross or MA price cross and volume
    above average; short mirrored. Exits via technical reversal, percent stop/take-profit, trailing
    stop, and optional ATR stop. Source backtest ``period: 1d`` but executable entry TF ``15`` →
    ``15-MINUTE-LAST-EXTERNAL`` with native ``4-HOUR`` confluence feed.
    2026-08-18: Confluence MA filter uses entry close vs HTF MA (Pine ``close > ma_conf``).

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A reversal closes the open
    position reduce-only first and opens only in ``on_position_closed`` once flat with
    no pending orders. Any exit (technical, stop, take-profit, trailing or ATR) cancels
    open orders and closes reduce-only, latching until flat with nothing pending. After
    a restart the stop, take-profit and trailing levels are rebuilt from ``avg_px_open``;
    a net position without a strategy record is closed through the latch.

    Known port limitation kept unchanged: Nautilus RSI values are 0-1 while the
    50/40/60/70/30 levels are 0-100, so long entries cannot trigger and shorts are
    closed by the RSI-oversold technical exit on the next completed bar.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    exit restore and exit latch.
    """

    def __init__(self, config: MtfEmaMaRsiConfluenceFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.0 < config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be a fraction between 0 and 1")
        if not (config.use_stop_loss or config.use_trailing_stop):
            raise ValueError("use_stop_loss or use_trailing_stop must be enabled")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_bar_type = config.bar_type
        self.htf_bar_type = _derive_bar_type(config.instrument_id, config.htf_bar_spec)
        self._ema_short = ExponentialMovingAverage(int(config.ema_short_length))
        self._ema_long = ExponentialMovingAverage(int(config.ema_long_length))
        self._ma = SimpleMovingAverage(int(config.ma_length))
        self._rsi_slow = RelativeStrengthIndex(int(config.rsi_slow_length), ma_type=MovingAverageType.WILDER)
        self._rsi_fast = RelativeStrengthIndex(int(config.rsi_fast_length), ma_type=MovingAverageType.WILDER)
        self._volume_ma = SimpleMovingAverage(int(config.volume_ma_length))
        self._atr = AverageTrueRange(int(config.atr_length))
        self._htf_ema_short = ExponentialMovingAverage(int(config.ema_short_length))
        self._htf_ema_long = ExponentialMovingAverage(int(config.ema_long_length))
        self._htf_ma = SimpleMovingAverage(int(config.ma_length))
        self._htf_rsi_slow = RelativeStrengthIndex(int(config.rsi_slow_length), ma_type=MovingAverageType.WILDER)
        self._htf_rsi_fast = RelativeStrengthIndex(int(config.rsi_fast_length), ma_type=MovingAverageType.WILDER)
        self._htf_close: float | None = None
        self._prev_ema_short: float | None = None
        self._prev_ema_long: float | None = None
        self._prev_close: float | None = None
        self._prev_ma: float | None = None
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._trailing_stop_price = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.htf_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.htf_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.htf_bar_type:
            self._advance_htf(data)
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.htf_bar_type:
            self._advance_htf(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return

        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and self._entry_price <= 0.0:
            # Restart: rebuild stop, take-profit and trailing levels from the actual average fill.
            self._restore_exits(is_long=is_long)
        # Exits use indicator values from before this bar's update, as in the source.
        risk_exit = in_position and (
            self._strategy_entry() is None
            or self._manage_exits(high=high, low=low, close=close, long=is_long)
        )
        signals = self._advance(bar, trade=True)
        if self._exit_pending or risk_exit:
            self._reset_position_state()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return

        side = None
        if signals["long"] and not is_long:
            side = OrderSide.BUY
        elif signals["short"] and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self._reset_position_state()
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _advance_htf(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self._htf_close = close
        self._htf_ema_short.update_raw(close)
        self._htf_ema_long.update_raw(close)
        self._htf_ma.update_raw(close)
        self._htf_rsi_slow.update_raw(close)
        self._htf_rsi_fast.update_raw(close)

    def _htf_ready(self) -> bool:
        return all(
            x.initialized
            for x in (
                self._htf_ema_short,
                self._htf_ema_long,
                self._htf_ma,
                self._htf_rsi_slow,
                self._htf_rsi_fast,
            )
        ) and self._htf_close is not None

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()

        prev_ema_short = self._prev_ema_short
        prev_ema_long = self._prev_ema_long
        prev_close = self._prev_close
        prev_ma = self._prev_ma

        self._ema_short.update_raw(close)
        self._ema_long.update_raw(close)
        self._ma.update_raw(close)
        self._rsi_slow.update_raw(close)
        self._rsi_fast.update_raw(close)
        self._volume_ma.update_raw(volume)
        self._atr.update_raw(high, low, close)

        if not all(
            x.initialized
            for x in (
                self._ema_short,
                self._ema_long,
                self._ma,
                self._rsi_slow,
                self._rsi_fast,
                self._volume_ma,
            )
        ):
            return None

        ema_short = float(self._ema_short.value)
        ema_long = float(self._ema_long.value)
        ma_val = float(self._ma.value)
        rsi_slow = float(self._rsi_slow.value)
        rsi_fast = float(self._rsi_fast.value)
        vol_ok = volume > float(self._volume_ma.value)

        self._prev_ema_short = ema_short
        self._prev_ema_long = ema_long
        self._prev_close = close
        self._prev_ma = ma_val

        if not trade or not self._htf_ready():
            return None

        htf_ema_short = float(self._htf_ema_short.value)
        htf_ema_long = float(self._htf_ema_long.value)
        htf_ma = float(self._htf_ma.value)
        htf_rsi_slow = float(self._htf_rsi_slow.value)
        htf_rsi_fast = float(self._htf_rsi_fast.value)

        long_entry = (
            ema_short > ema_long
            and close > ma_val
            and rsi_fast > rsi_slow
            and rsi_fast > 50.0
            and vol_ok
        )
        short_entry = (
            ema_short < ema_long
            and close < ma_val
            and rsi_fast < rsi_slow
            and rsi_fast < 50.0
            and vol_ok
        )
        long_conf = (
            htf_ema_short > htf_ema_long
            and close > htf_ma
            and htf_rsi_slow > 40.0
            and htf_rsi_fast > htf_rsi_slow
        )
        short_conf = (
            htf_ema_short < htf_ema_long
            and close < htf_ma
            and htf_rsi_slow < 60.0
            and htf_rsi_fast < htf_rsi_slow
        )

        ema_cross_up = False
        ema_cross_down = False
        ma_cross_up = False
        ma_cross_down = False
        if prev_ema_short is not None and prev_ema_long is not None:
            ema_cross_up = _crossed_over(prev_ema_short, prev_ema_long, ema_short, ema_long)
            ema_cross_down = _crossed_under(prev_ema_short, prev_ema_long, ema_short, ema_long)
        if prev_close is not None and prev_ma is not None:
            ma_cross_up = _crossed_over(prev_close, prev_ma, close, ma_val)
            ma_cross_down = _crossed_under(prev_close, prev_ma, close, ma_val)

        long_sig = long_entry and long_conf and (ema_cross_up or ma_cross_up)
        short_sig = short_entry and short_conf and (ema_cross_down or ma_cross_down)
        return {"long": long_sig, "short": short_sig}

    def _arm_entry(self, close: float, *, long: bool) -> None:
        self._entry_price = close
        sl = float(self.config.stop_loss_pct)
        tp = float(self.config.take_profit_pct)
        trail = float(self.config.trailing_pct)
        if long:
            self._stop_price = close * (1.0 - sl) if self.config.use_stop_loss else 0.0
            self._take_profit_price = close * (1.0 + tp) if self.config.use_take_profit else 0.0
            self._trailing_stop_price = close * (1.0 - trail) if self.config.use_trailing_stop else 0.0
        else:
            self._stop_price = close * (1.0 + sl) if self.config.use_stop_loss else 0.0
            self._take_profit_price = close * (1.0 - tp) if self.config.use_take_profit else 0.0
            self._trailing_stop_price = close * (1.0 + trail) if self.config.use_trailing_stop else 0.0

    def _manage_exits(self, *, high: float, low: float, close: float, long: bool) -> bool:
        ema_short = float(self._ema_short.value)
        ema_long = float(self._ema_long.value)
        rsi_fast = float(self._rsi_fast.value)
        atr_val = float(self._atr.value) if self._atr.initialized else 0.0

        if long and self.config.use_trailing_stop and close > self._entry_price:
            trail = close * (1.0 - float(self.config.trailing_pct))
            self._trailing_stop_price = max(self._trailing_stop_price, trail)

        if not long and self.config.use_trailing_stop and close < self._entry_price:
            trail = close * (1.0 + float(self.config.trailing_pct))
            self._trailing_stop_price = min(self._trailing_stop_price, trail)

        tech_exit = (
            (long and (ema_short < ema_long or rsi_fast > float(self.config.rsi_overbought)))
            or (not long and (ema_short > ema_long or rsi_fast < float(self.config.rsi_oversold)))
        )
        stop_hit = (
            (long and self.config.use_stop_loss and self._stop_price > 0.0 and low < self._stop_price)
            or (not long and self.config.use_stop_loss and self._stop_price > 0.0 and high > self._stop_price)
        )
        tp_hit = (
            (long and self.config.use_take_profit and self._take_profit_price > 0.0 and high > self._take_profit_price)
            or (not long and self.config.use_take_profit and self._take_profit_price > 0.0 and low < self._take_profit_price)
        )
        trail_hit = (
            (long and self.config.use_trailing_stop and self._trailing_stop_price > 0.0 and low < self._trailing_stop_price)
            or (not long and self.config.use_trailing_stop and self._trailing_stop_price > 0.0 and high > self._trailing_stop_price)
        )
        atr_hit = False
        if self.config.use_atr_exits and atr_val > 0.0:
            if long and low <= close - atr_val * float(self.config.atr_multiplier):
                atr_hit = True
            if not long and high >= close + atr_val * float(self.config.atr_multiplier):
                atr_hit = True

        return bool(tech_exit or stop_hit or tp_hit or trail_hit or atr_hit)

    def _restore_exits(self, *, is_long: bool) -> None:
        entry = self._strategy_entry()
        if entry is not None:
            self._arm_entry(entry, long=is_long)

    def _reset_position_state(self) -> None:
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._trailing_stop_price = 0.0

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

    def _strategy_entry(self) -> float | None:
        """Actual average fill of the strategy position record, or None when missing."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )
        self._arm_entry(price, long=side == OrderSide.BUY)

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
        self.unsubscribe_bars(self.htf_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._ema_short.reset()
        self._ema_long.reset()
        self._ma.reset()
        self._rsi_slow.reset()
        self._rsi_fast.reset()
        self._volume_ma.reset()
        self._atr.reset()
        self._htf_ema_short.reset()
        self._htf_ema_long.reset()
        self._htf_ma.reset()
        self._htf_rsi_slow.reset()
        self._htf_rsi_fast.reset()
        self._htf_close = None
        self._prev_ema_short = None
        self._prev_ema_long = None
        self._prev_close = None
        self._prev_ma = None
        self._reset_position_state()
