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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ut-bot-trend-ema-bracket-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _WilderRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value = 0.0
        self._pending: list[float] = []
        self._ready = False

    def update(self, src: float) -> float | None:
        if not self._ready:
            self._pending.append(src)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            self._ready = True
            return self.value
        self.value = ((self.length - 1) * self.value + src) / self.length
        return self.value


class _AtrTrail:
    def __init__(self, atr_period: int, key: float) -> None:
        self._atr = _WilderRma(atr_period)
        self._key = key
        self.value: float | None = None
        self._prev_src: float | None = None
        self._prev_close: float | None = None

    def update(self, high: float, low: float, close: float, src: float) -> None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        atr_val = self._atr.update(tr)
        self._prev_close = close
        if atr_val is None:
            self._prev_src = src
            return
        n_loss = self._key * atr_val
        prior = 0.0 if self.value is None else self.value
        prior_src = src if self._prev_src is None else self._prev_src
        if src > prior and prior_src > prior:
            self.value = max(prior, src - n_loss)
        elif src < prior and prior_src < prior:
            self.value = min(prior, src + n_loss)
        elif src > prior:
            self.value = src - n_loss
        else:
            self.value = src + n_loss
        self._prev_src = src

    @property
    def initialized(self) -> bool:
        return self.value is not None


class UtBotTrendEmaBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    trend_bar_spec: str = "5-MINUTE-LAST-EXTERNAL"
    long_key: PositiveFloat = 1.0
    long_atr_period: PositiveInt = 10
    short_key: PositiveFloat = 7.0
    short_atr_period: PositiveInt = 2
    trend_ema_length: PositiveInt = 50
    signal_ema_length: PositiveInt = 21
    use_heikin_ashi: bool = True
    tp1_pct: PositiveFloat = 0.5
    tp2_pct: PositiveFloat = 1.0
    sl_pct: PositiveFloat = 1.0
    tp1_qty: PositiveFloat = 0.5
    tp2_qty: PositiveFloat = 0.5
    trade_type: str = "Both"
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class UtBotTrendEmaBracketFlip(Strategy):
    """UT Bot with 5m trend EMA filter and dual percent brackets.

    FMZ index 4302 (Multi-Timeframe-Trend-Following-Strategy-with-ATR-Based-Take-Profit-and-Stop-Loss.md).
    Long when ``src > trail`` and ``crossover(ema(src,21), trail)`` with
    ``close > trendEma_5min``; short mirrored. Heikin-Ashi close on chart bars;
    5-minute EMA(50) trend filter. Percent TP1/TP2/SL brackets with 50/50 split.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL`` plus ``5-MINUTE`` HTF.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A flip closes the open
    position reduce-only first and opens only in ``on_position_closed`` once flat with
    no pending orders. The source bracket is kept: its ``sl_pct`` stop (raised to TP1
    after TP1 trades) is the loss exit (cancel open orders, reduce-only close, latched
    until flat, no entry that bar); the TP2 target closes reduce-only and a same-bar
    signal opens only after the close is confirmed flat. Brackets missing after a
    restart are rebuilt from the actual average fill (``avg_px_open``); a position
    without a strategy record is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    restart-safe bracket rebuild and exit latch.
    """

    def __init__(self, config: UtBotTrendEmaBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.sl_pct < 100.0:
            raise ValueError("sl_pct must be at least 0.1 and below 100")
        if config.tp1_qty + config.tp2_qty > 1.0:
            raise ValueError("tp1_qty + tp2_qty must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.trend_bar_type = BarType.from_str(f"{config.instrument_id}-{config.trend_bar_spec}")
        self._trail_long = _AtrTrail(int(config.long_atr_period), float(config.long_key))
        self._trail_short = _AtrTrail(int(config.short_atr_period), float(config.short_key))
        self._signal_ema = ExponentialMovingAverage(int(config.signal_ema_length))
        self._trend_ema = ExponentialMovingAverage(int(config.trend_ema_length))
        self._trend_ema_value = 0.0
        self._prev_ha_open: float | None = None
        self._prev_ha_close: float | None = None
        self._prev_src: float | None = None
        self._prev_trail_long: float | None = None
        self._prev_trail_short: float | None = None
        self._prev_signal_ema: float | None = None
        self._stop_price = 0.0
        self._tp1_price = 0.0
        self._tp2_price = 0.0
        self._tp1_done = False
        self._bracket_side: OrderSide | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.trend_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.trend_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.trend_bar_type:
            self._trend_ema.update_raw(data.close.as_double())
            if self._trend_ema.initialized:
                self._trend_ema_value = float(self._trend_ema.value)
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.trend_bar_type:
            self._trend_ema.update_raw(bar.close.as_double())
            if self._trend_ema.initialized:
                self._trend_ema_value = float(self._trend_ema.value)
            return
        if bar.bar_type != self.signal_bar_type:
            return
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        buy_sig, sell_sig = self._advance(bar, trade=True)
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        allow_long = self.config.trade_type in {"Both", "Buy Only"}
        allow_short = self.config.trade_type in {"Both", "Sell Only"}
        buy_sig = buy_sig and allow_long
        sell_sig = sell_sig and allow_short
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if in_position:
            hit = self._bracket_hit(high=high, low=low, is_long=is_long)
            if hit == "stop":
                self._clear_brackets()
                self._latch_exit(True)
                return
            if hit == "target":
                self._clear_brackets()
                self.close_all_positions(trade_id, reduce_only=True)
                if buy_sig or sell_sig:
                    # Open only after the target close is confirmed flat.
                    self._deferred_entry = (OrderSide.BUY if buy_sig else OrderSide.SELL, close)
                return
        if self._has_pending():
            return
        if buy_sig and not is_long:
            entry = (OrderSide.BUY, close)
        elif sell_sig and not is_short:
            entry = (OrderSide.SELL, close)
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._clear_brackets()
            self._deferred_entry = entry
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._open(*entry)

    def _ha_close(self, bar: Bar) -> float:
        o = bar.open.as_double()
        h = bar.high.as_double()
        l = bar.low.as_double()
        c = bar.close.as_double()
        if self.config.use_heikin_ashi:
            ha_close = (o + h + l + c) / 4.0
            if self._prev_ha_open is None or self._prev_ha_close is None:
                ha_open = (o + c) / 2.0
            else:
                ha_open = (self._prev_ha_open + self._prev_ha_close) / 2.0
            self._prev_ha_open = ha_open
            self._prev_ha_close = ha_close
            return ha_close
        return c

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        src = self._ha_close(bar)
        self._trail_long.update(high, low, close, src)
        self._trail_short.update(high, low, close, src)
        self._signal_ema.update_raw(src)
        buy_sig = sell_sig = False
        trail_long = self._trail_long.value
        trail_short = self._trail_short.value
        signal_ema = float(self._signal_ema.value) if self._signal_ema.initialized else None
        if (
            trade
            and trail_long is not None
            and trail_short is not None
            and signal_ema is not None
            and self._prev_src is not None
            and self._prev_trail_long is not None
            and self._prev_trail_short is not None
            and self._prev_signal_ema is not None
            and self._trend_ema.initialized
        ):
            buy_sig = (
                src > trail_long
                and _crossed_over(self._prev_signal_ema, self._prev_trail_long, signal_ema, trail_long)
                and close > self._trend_ema_value
            )
            sell_sig = (
                src < trail_short
                and _crossed_over(self._prev_trail_short, self._prev_signal_ema, trail_short, signal_ema)
                and close < self._trend_ema_value
            )
        if trail_long is not None:
            self._prev_trail_long = trail_long
        if trail_short is not None:
            self._prev_trail_short = trail_short
        if signal_ema is not None:
            self._prev_signal_ema = signal_ema
        self._prev_src = src
        return buy_sig, sell_sig

    def _arm_brackets(self, *, entry: float, long: bool) -> None:
        tp1 = float(self.config.tp1_pct) / 100.0
        tp2 = float(self.config.tp2_pct) / 100.0
        sl = float(self.config.sl_pct) / 100.0
        if long:
            self._tp1_price = entry * (1.0 + tp1)
            self._tp2_price = entry * (1.0 + tp2)
            self._stop_price = entry * (1.0 - sl)
        else:
            self._tp1_price = entry * (1.0 - tp1)
            self._tp2_price = entry * (1.0 - tp2)
            self._stop_price = entry * (1.0 + sl)
        self._tp1_done = False
        self._bracket_side = OrderSide.BUY if long else OrderSide.SELL

    def _bracket_hit(self, *, high: float, low: float, is_long: bool) -> str | None:
        """Return ``"stop"``, ``"target"`` or ``None``; rebuild missing brackets from the fill."""
        side = OrderSide.BUY if is_long else OrderSide.SELL
        if self._bracket_side != side or self._stop_price <= 0.0:
            positions = self.cache.positions_open(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
            if not positions or float(positions[0].avg_px_open) <= 0.0:
                # Net position without a strategy position record: exit rather than hold unprotected.
                return "stop"
            self._arm_brackets(entry=float(positions[0].avg_px_open), long=is_long)
        if is_long:
            if low <= self._stop_price:
                return "stop"
            if not self._tp1_done and high >= self._tp1_price:
                self._tp1_done = True
                self._stop_price = max(self._stop_price, self._tp1_price)
            return "target" if high >= self._tp2_price else None
        if high >= self._stop_price:
            return "stop"
        if not self._tp1_done and low <= self._tp1_price:
            self._tp1_done = True
            self._stop_price = min(self._stop_price, self._tp1_price)
        return "target" if low <= self._tp2_price else None

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._tp1_price = 0.0
        self._tp2_price = 0.0
        self._tp1_done = False
        self._bracket_side = None

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(*entry)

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

    def _open(self, side: OrderSide, price: float) -> None:
        if self._enter(side, price):
            self._arm_brackets(entry=price, long=side == OrderSide.BUY)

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
        self._clear_brackets()
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.trend_bar_type)

    def on_reset(self) -> None:
        self._prev_src = None
        self._prev_trail_long = self._prev_trail_short = None
        self._prev_signal_ema = None
        self._prev_ha_open = self._prev_ha_close = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
