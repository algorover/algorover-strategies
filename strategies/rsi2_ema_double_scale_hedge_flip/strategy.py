from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi2-ema-double-scale-hedge-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class Rsi2EmaDoubleScaleHedgeFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_slow_length: PositiveInt = 14
    rsi_fast_length: PositiveInt = 2
    rsi_slow_long_max: PositiveFloat = 31.0
    rsi_slow_short_min: PositiveFloat = 69.0
    rsi_fast_long_cross: PositiveFloat = 10.0
    rsi_fast_short_cross: PositiveFloat = 90.0
    ema_fast_length: PositiveInt = 50
    ema_mid_length: PositiveInt = 100
    ema_slow_length: PositiveInt = 200
    scale_multiplier: PositiveFloat = 2.0
    warmup_days: PositiveInt = 90
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Rsi2EmaDoubleScaleHedgeFlip(Strategy):
    """RSI/EMA hedge entries with RSI take-profit (source doubling scale-ins inactive).

    FMZ index 4173 (多重RSI-EMA动量对冲增仓策略-Multi-RSI-EMA-Momentum-Hedging-Strategy-with-Position-Scaling.md).
    Long when RSI14[1]<31, RSI2 crosses above 10, and EMA50<EMA100<EMA200; short when RSI14[1]>69,
    RSI2 crosses below 90, and EMA stack is bullish. Pine ``qty=abs(position)*2`` scale-in only
    applies when ``pyramiding>0``; executable header omits it (default 0), so same-direction
    entries while positioned are ignored. First entry maps ``equity*leverage/close`` to
    ``order_fraction``. RSI extremes close when price is beyond average entry. Source
    ``period: 10m`` (unsupported) → ``15-MINUTE-LAST-EXTERNAL``.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``; sizing method ``_base_qty``). A signal against an
    open position closes reduce-only first and opens the new side only in
    ``on_position_closed`` once flat with nothing pending. The source has no loss exit, so
    ``stop_loss_pct`` closes when a completed bar breaches that distance from the actual
    average entry (also after a restart); a net position without a strategy position
    record is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: Rsi2EmaDoubleScaleHedgeFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi_slow = RelativeStrengthIndex(int(config.rsi_slow_length), ma_type=MovingAverageType.WILDER)
        self._rsi_fast = RelativeStrengthIndex(int(config.rsi_fast_length), ma_type=MovingAverageType.WILDER)
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema_mid = ExponentialMovingAverage(int(config.ema_mid_length))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow_length))
        self._prev_rsi_slow: float | None = None
        self._prev_rsi_fast: float | None = None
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
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar, trade=True)
        if signals is None:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return
        avg_px = self._average_entry() or 0.0

        if is_long and signals["tp_long"] and avg_px > 0.0 and close > avg_px:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if is_short and signals["tp_short"] and avg_px > 0.0 and close < avg_px:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if signals["long"]:
            if is_long:
                return
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif signals["short"]:
            if is_short:
                return
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        prev_slow = self._prev_rsi_slow
        prev_fast = self._prev_rsi_fast

        self._rsi_slow.update_raw(close)
        self._rsi_fast.update_raw(close)
        self._ema_fast.update_raw(close)
        self._ema_mid.update_raw(close)
        self._ema_slow.update_raw(close)

        if not all(
            x.initialized
            for x in (self._rsi_slow, self._rsi_fast, self._ema_fast, self._ema_mid, self._ema_slow)
        ):
            return None

        rsi_slow = float(self._rsi_slow.value) * 100.0
        rsi_fast = float(self._rsi_fast.value) * 100.0
        ema_fast = float(self._ema_fast.value)
        ema_mid = float(self._ema_mid.value)
        ema_slow = float(self._ema_slow.value)

        long_sig = short_sig = tp_long = tp_short = False
        if prev_slow is not None and prev_fast is not None:
            bear_stack = ema_fast < ema_mid < ema_slow
            bull_stack = ema_fast > ema_mid > ema_slow
            long_sig = (
                prev_slow < float(self.config.rsi_slow_long_max)
                and _crossed_over(
                    prev_fast,
                    float(self.config.rsi_fast_long_cross),
                    rsi_fast,
                    float(self.config.rsi_fast_long_cross),
                )
                and bear_stack
            )
            short_sig = (
                prev_slow > float(self.config.rsi_slow_short_min)
                and _crossed_under(
                    prev_fast,
                    float(self.config.rsi_fast_short_cross),
                    rsi_fast,
                    float(self.config.rsi_fast_short_cross),
                )
                and bull_stack
            )
            tp_long = (
                rsi_slow > float(self.config.rsi_slow_short_min)
                and rsi_fast > float(self.config.rsi_fast_short_cross)
            )
            tp_short = (
                rsi_slow < float(self.config.rsi_slow_long_max)
                and rsi_fast < float(self.config.rsi_fast_long_cross)
            )

        self._prev_rsi_slow = rsi_slow
        self._prev_rsi_fast = rsi_fast
        if not trade:
            return None
        return {"long": long_sig, "short": short_sig, "tp_long": tp_long, "tp_short": tp_short}

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._base_qty(price)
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

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, checked on completed bars."""
        entry = self._average_entry()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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

    def _base_qty(self, price: float):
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
        self._rsi_slow.reset()
        self._rsi_fast.reset()
        self._ema_fast.reset()
        self._ema_mid.reset()
        self._ema_slow.reset()
        self._prev_rsi_slow = None
        self._prev_rsi_fast = None
        self._exit_pending = False
        self._deferred_entry = None
