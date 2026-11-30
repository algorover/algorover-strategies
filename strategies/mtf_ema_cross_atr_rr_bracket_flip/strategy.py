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
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "mtf-ema-cross-atr-rr-bracket-flip"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class MtfEmaCrossAtrRrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf_bar_spec: str = "4-HOUR-LAST-EXTERNAL"
    fast_ema_length: PositiveInt = 27
    slow_ema_length: PositiveInt = 63
    htf_fast_ema_length: PositiveInt = 9
    htf_slow_ema_length: PositiveInt = 21
    atr_period: PositiveInt = 42
    atr_risk_multiple: PositiveFloat = 1.5
    risk_reward_ratio: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfEmaCrossAtrRrBracketFlip(Strategy):
    """1h EMA cross with 4h filter and ATR risk-reward bracket flips.

    FMZ index 4082 (多时间框架融合型指数均线交叉策略-Multi-Timeframe-Exponential-Moving-Average-Crossover-Strategy-with-Risk-Reward-Optimization.md).
    Pine ``upTrend``/``downTrend`` require chart EMA stack plus price vs HTF fast EMA; entries on
    close crossing slow EMA with ``strategy.exit`` stop/limit from 1.5×ATR risk and 5R reward.
    Source ``period: 3h`` unsupported on Binance → ``1-HOUR-LAST-EXTERNAL``; EMA/ATR lengths
    rescaled 3h→1h (9→27, 21→63, 14→42). HTF ``240`` → native ``4-HOUR`` feed.
    Review 2026-08-18: ATR uses Pine ``ta.atr`` Wilder smoothing.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A reversal closes the open
    position reduce-only first and opens only in ``on_position_closed`` once flat with
    no pending orders. The ATR bracket is armed when the entry is submitted and checked
    on completed-bar closes; a hit cancels open orders and closes reduce-only, latching
    until flat with nothing pending. After a restart the bracket is rebuilt from
    ``avg_px_open`` with the current ATR; if it cannot be rebuilt, or the net position
    has no strategy record, the position is closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    bracket restore and exit latch.
    """

    def __init__(self, config: MtfEmaCrossAtrRrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.fast_ema_length >= config.slow_ema_length:
            raise ValueError("fast_ema_length must be less than slow_ema_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.atr_risk_multiple < 0.01:
            raise ValueError("atr_risk_multiple must be at least 0.01")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_bar_type = config.bar_type
        self.htf_bar_type = _derive_bar_type(config.instrument_id, config.htf_bar_spec)
        self._ema_fast = ExponentialMovingAverage(int(config.fast_ema_length))
        self._ema_slow = ExponentialMovingAverage(int(config.slow_ema_length))
        self._htf_ema_fast = ExponentialMovingAverage(int(config.htf_fast_ema_length))
        self._htf_ema_slow = ExponentialMovingAverage(int(config.htf_slow_ema_length))
        self._atr = AverageTrueRange(int(config.atr_period), ma_type=MovingAverageType.WILDER)
        self._htf_fast_val = 0.0
        self._htf_ready = False
        self._prev_close: float | None = None
        self._prev_slow: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
            self._advance_htf(data.close.as_double())
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.htf_bar_type:
            self._advance_htf(bar.close.as_double())
            return
        if bar.bar_type != self.signal_bar_type:
            return

        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signals = self._advance(bar, trade=True)
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and self._stop_price <= 0.0:
            # Restart: rebuild the ATR bracket from the actual average fill.
            self._restore_bracket(is_long=is_long)
        risk_exit = in_position and self._risk_exit(close, is_long=is_long)
        if self._exit_pending or risk_exit:
            self._clear_bracket()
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
            self._clear_bracket()
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _advance_htf(self, close: float) -> None:
        self._htf_ema_fast.update_raw(close)
        self._htf_ema_slow.update_raw(close)
        if self._htf_ema_fast.initialized:
            self._htf_fast_val = float(self._htf_ema_fast.value)
            self._htf_ready = True

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_close = self._prev_close
        prev_slow = self._prev_slow

        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        self._atr.update_raw(high, low, close)

        if not all(
            x.initialized
            for x in (self._ema_fast, self._ema_slow, self._atr)
        ) or not self._htf_ready:
            self._prev_close = close
            if self._ema_slow.initialized:
                self._prev_slow = float(self._ema_slow.value)
            return None

        fast_val = float(self._ema_fast.value)
        slow_val = float(self._ema_slow.value)
        up_trend = fast_val > slow_val and close > self._htf_fast_val
        down_trend = fast_val < slow_val and close < self._htf_fast_val
        long_sig = short_sig = False
        if prev_close is not None and prev_slow is not None:
            long_sig = up_trend and _crossed_over(prev_close, prev_slow, close, slow_val)
            short_sig = down_trend and _crossed_under(prev_close, prev_slow, close, slow_val)

        self._prev_close = close
        self._prev_slow = slow_val
        if not trade:
            return None
        return {"long": long_sig, "short": short_sig}

    def _arm_bracket(self, entry: float, *, long: bool) -> None:
        risk = float(self._atr.value) * float(self.config.atr_risk_multiple)
        reward = risk * float(self.config.risk_reward_ratio)
        if long:
            self._stop_price = entry - risk
            self._take_profit_price = entry + reward
        else:
            self._stop_price = entry + risk
            self._take_profit_price = entry - reward

    def _restore_bracket(self, *, is_long: bool) -> None:
        entry = self._strategy_entry()
        if entry is not None and self._atr.initialized and float(self._atr.value) > 0.0:
            self._arm_bracket(entry, long=is_long)

    def _risk_exit(self, close: float, *, is_long: bool) -> bool:
        if self._strategy_entry() is None or self._stop_price <= 0.0:
            # Missing strategy record or bracket that cannot be rebuilt: exit, never hold unprotected.
            return True
        if is_long:
            return close <= self._stop_price or close >= self._take_profit_price
        return close >= self._stop_price or close <= self._take_profit_price

    def _clear_bracket(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
        self.unsubscribe_bars(self.htf_bar_type)

    def on_reset(self) -> None:
        self._ema_fast.reset()
        self._ema_slow.reset()
        self._htf_ema_fast.reset()
        self._htf_ema_slow.reset()
        self._atr.reset()
        self._htf_fast_val = 0.0
        self._htf_ready = False
        self._prev_close = None
        self._prev_slow = None
        self._clear_bracket()
        self._exit_pending = False
        self._deferred_entry = None
