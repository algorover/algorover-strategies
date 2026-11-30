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
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, RelativeStrengthIndex
from nautilus_trader.indicators import MovingAverageType, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma-cross-rsi-bb-atr-flip"


def crossed_over(prev_fast: float, prev_slow: float, fast: float, slow: float) -> bool:
    return prev_fast <= prev_slow and fast > slow


def crossed_under(prev_fast: float, prev_slow: float, fast: float, slow: float) -> bool:
    return prev_fast >= prev_slow and fast < slow


class SmaCrossRsiBbAtrFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_sma_period: PositiveInt = 5
    slow_sma_period: PositiveInt = 20
    rsi_period: PositiveInt = 14
    rsi_upper: PositiveFloat = 70.0
    rsi_lower: PositiveFloat = 30.0
    bb_period: PositiveInt = 20
    bb_std: PositiveFloat = 2.0
    atr_period: PositiveInt = 14
    atr_stop_mult: PositiveFloat = 2.0
    atr_tp_mult: PositiveFloat = 4.0
    warmup_days: PositiveInt = 45
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SmaCrossRsiBbAtrFlip(Strategy):
    """SMA cross with RSI and Bollinger filters and ATR brackets.

    FMZ index 3912. Long on fast SMA cross above slow with RSI < 70 and close below
    upper BB; short symmetric; ATR-based stop (2x) and target (4x). Source
    ``period: 3m`` → ``3-MINUTE-LAST-EXTERNAL``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). The
    source same-bar flip is replaced by a reduce-only close first; the new side opens only
    in ``on_position_closed`` once flat with nothing pending. The frozen ATR stop/target
    from the signal close remains the loss exit; a bracket hit, or an open position
    without bracket state (for example after a restart, when the signal ATR is not
    recoverable), cancels orders and latches reduce-only closes until flat.
    """

    def __init__(self, config: SmaCrossRsiBbAtrFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if config.atr_stop_mult < 0.1:
            raise ValueError("atr_stop_mult must be >= 0.1")
        cap = max(int(config.slow_sma_period), int(config.bb_period), int(config.atr_period)) + 8
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._closes: deque[float] = deque(maxlen=cap)
        self._rsi = RelativeStrengthIndex(int(config.rsi_period), ma_type=MovingAverageType.WILDER)
        self._atr = AverageTrueRange(int(config.atr_period), ma_type=MovingAverageType.WILDER)
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._bracket_side: str | None = None
        self._last_atr: float | None = None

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
        signals = self._signals(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None:
            return
        exiting = (is_long and signals["exit_long"]) or (is_short and signals["exit_short"])
        side = None
        if signals["long"] and not is_long:
            side = OrderSide.BUY
        elif signals["short"] and not is_short:
            side = OrderSide.SELL
        if exiting or (side is not None and in_position):
            # Close reduce-only first; a new side opens only once actually flat.
            if side is not None and not self._has_pending():
                self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        if side is None or self._has_pending():
            return
        self._enter(side, close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._closes.append(close)
        self._rsi.update_raw(close)
        self._atr.update_raw(high, low, close)
        slow_len = int(self.config.slow_sma_period)
        if len(self._closes) < slow_len or not self._rsi.initialized or not self._atr.initialized:
            return None

        closes = list(self._closes)
        fast_len = int(self.config.fast_sma_period)
        fast = sum(closes[-fast_len:]) / fast_len
        slow = sum(closes[-slow_len:]) / slow_len
        bb_len = int(self.config.bb_period)
        basis = sum(closes[-bb_len:]) / bb_len
        variance = sum((x - basis) ** 2 for x in closes[-bb_len:]) / bb_len
        stdev = variance ** 0.5
        upper = basis + float(self.config.bb_std) * stdev
        lower = basis - float(self.config.bb_std) * stdev
        rsi = float(self._rsi.value)
        atr = float(self._atr.value)

        if self._prev_fast is None or self._prev_slow is None:
            self._prev_fast = fast
            self._prev_slow = slow
            return None

        long_cond = (
            crossed_over(self._prev_fast, self._prev_slow, fast, slow)
            and rsi < float(self.config.rsi_upper)
            and close < upper
        )
        short_cond = (
            crossed_under(self._prev_fast, self._prev_slow, fast, slow)
            and rsi > float(self.config.rsi_lower)
            and close > lower
        )
        self._prev_fast = fast
        self._prev_slow = slow

        if not trade:
            return {"long": False, "short": False, "atr": atr}
        return {"long": long_cond, "short": short_cond, "atr": atr}

    def _set_brackets(self, *, entry: float, long: bool, atr: float) -> None:
        sl = atr * float(self.config.atr_stop_mult)
        tp = atr * float(self.config.atr_tp_mult)
        if long:
            self._stop_price = entry - sl
            self._take_profit_price = entry + tp
        else:
            self._stop_price = entry + sl
            self._take_profit_price = entry - tp
        self._bracket_side = "long" if long else "short"

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Frozen source ATR bracket; a position without bracket state is closed."""
        side = "long" if is_long else "short"
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0 or self._bracket_side != side:
            # Restart or unknown position: the signal-bar ATR levels are not recoverable.
            return True
        high = bar.high.as_double()
        low = bar.low.as_double()
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._bracket_side = None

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
        self._enter(side, price)

    def _signals(self, bar: Bar) -> dict[str, bool] | None:
        signals = self._advance(bar, trade=True)
        if signals is None:
            return None
        self._last_atr = float(signals["atr"])
        return {"long": bool(signals["long"]), "short": bool(signals["short"]),
                "exit_long": False, "exit_short": False}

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
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )
            if self._last_atr is not None:
                # Source ATR bracket from the signal close, frozen for the position's life.
                self._set_brackets(entry=price, long=side == OrderSide.BUY, atr=self._last_atr)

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
        self._closes.clear()
        self._rsi.reset()
        self._atr.reset()
        self._prev_fast = None
        self._prev_slow = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
