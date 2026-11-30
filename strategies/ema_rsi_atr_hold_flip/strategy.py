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
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema-rsi-atr-hold-flip"


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            return self.value
        self.value = ((self.length - 1) * self.value + tr) / self.length
        return self.value


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self.period = period
        self._up = 0.0
        self._down = 0.0
        self._prev: float | None = None
        self._count = 0
        self.value = 50.0
        self.initialized = False

    def update(self, src: float) -> None:
        if self._prev is None:
            self._prev = src
            return
        change = src - self._prev
        self._prev = src
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self._count += 1
        if self._count <= self.period:
            self._up += gain
            self._down += loss
            if self._count == self.period:
                self._up /= self.period
                self._down /= self.period
                self.initialized = True
                self._set_value()
            return
        self._up = (self._up * (self.period - 1) + gain) / self.period
        self._down = (self._down * (self.period - 1) + loss) / self.period
        self.initialized = True
        self._set_value()

    def _set_value(self) -> None:
        if self._down == 0.0:
            self.value = 100.0
        elif self._up == 0.0:
            self.value = 0.0
        else:
            rs = self._up / self._down
            self.value = 100.0 - 100.0 / (1.0 + rs)


class EmaRsiAtrHoldFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast: PositiveInt = 20
    ema_slow: PositiveInt = 50
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    atr_length: PositiveInt = 14
    atr_threshold: PositiveFloat = 1.0
    hold_bars: PositiveInt = 5
    warmup_days: PositiveInt = 120
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaRsiAtrHoldFlip(Strategy):
    """EMA trend entries filtered by RSI and ATR with fixed hold exits.

    FMZ index 3780 (Multi-Period-EMA-Trend-Following-with-RSI-Overbought-Oversold-Dynamic-Optimization-Strategy.md).
    Long when EMA20>EMA50, close above fast EMA, RSI below overbought, and ATR above threshold;
    short on mirrored legs. ``strategy.close_all`` after ``hold_bars`` in position.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. Managed ``order_fraction`` replaces Pine sizing.

    Managed runtime contract: one netting position. Openings are sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. An opposite signal
    closes the open position reduce-only first and opens the new side only in
    ``on_position_closed`` once flat with no pending orders (dropped at the next bar).
    The added ``stop_loss_pct`` loss exit (not in the source) is checked on completed
    bars from the actual average entry price, so it also protects a position found
    after a restart; a hit cancels open orders and latches reduce-only closes until
    actually flat with no pending orders.

  Changelog:
    2026-08-17: increment ``hold_count`` from bar-open position before entries/exit (Pine order).
    2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
        stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: EmaRsiAtrHoldFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow))
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._atr = _WilderAtr(int(config.atr_length))
        self._hold_count = 0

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
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if self._exit_pending or (
            in_position
            and self._stop_hit(bar.high.as_double(), bar.low.as_double(), is_long=is_long)
        ):
            if not self._has_pending():
                self._advance(bar, trade=True)
            self._hold_count = 0
            # No entry on the exit path, even once the latch releases.
            self._latch_exit(in_position)
            return
        if self._has_pending():
            return

        if in_position:
            self._hold_count += 1
        else:
            self._hold_count = 0
        exit_on_hold = self._hold_count >= int(self.config.hold_bars)

        signals = self._advance(bar, trade=True)
        if signals is None:
            return

        close = bar.close.as_double()
        side: OrderSide | None = None
        if signals["long"] and not is_long:
            side = OrderSide.BUY
        elif signals["short"] and not is_short and not signals["long"]:
            side = OrderSide.SELL

        if side is not None and in_position:
            # Close the opposite side first; open only once actually flat.
            self._hold_count = 0
            self._pending_reversal = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if side is not None:
            self._enter(side, close)
            return
        if exit_on_hold and in_position:
            self.close_all_positions(trade_id, reduce_only=True)
            self._hold_count = 0

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        self._rsi.update(close)
        atr = self._atr.update(high, low, close)
        if (
            atr is None
            or not self._ema_fast.initialized
            or not self._ema_slow.initialized
            or not self._rsi.initialized
        ):
            return None
        ema_fast = float(self._ema_fast.value)
        ema_slow = float(self._ema_slow.value)
        rsi = float(self._rsi.value)
        uptrend = ema_fast > ema_slow
        downtrend = ema_fast < ema_slow
        long_sig = (
            uptrend
            and close > ema_fast
            and rsi < float(self.config.rsi_overbought)
            and atr > float(self.config.atr_threshold)
        )
        short_sig = (
            downtrend
            and close < ema_fast
            and rsi > float(self.config.rsi_oversold)
            and atr > float(self.config.atr_threshold)
        )
        if not trade:
            return {"long": False, "short": False}
        return {"long": long_sig, "short": short_sig}

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self._open_positions()
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        # Scaled by 100 so an exact boundary touch is not lost to float rounding.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def on_position_closed(self, event) -> None:
        if self._exit_pending:
            if not self._open_positions() and not self._has_pending():
                self._exit_pending = False
            return
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_reversal = None
        self._enter(*pending)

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

    def _qty(self, price: float) -> Quantity | None:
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
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema_fast.reset()
        self._ema_slow.reset()
        self._rsi = _WilderRsi(int(self.config.rsi_length))
        self._atr = _WilderAtr(int(self.config.atr_length))
        self._hold_count = 0
        self._exit_pending = False
        self._pending_reversal = None
