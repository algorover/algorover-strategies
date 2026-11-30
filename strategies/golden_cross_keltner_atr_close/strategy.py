from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "golden-cross-keltner-atr-close"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self._length = length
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
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            return self.value
        self.value = ((self._length - 1) * self.value + tr) / self._length
        return self.value

    def reset(self) -> None:
        self.value = None
        self._prev_close = None
        self._pending.clear()


class GoldenCrossKeltnerAtrCloseConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_length: PositiveInt = 21
    entry_atr_mult: PositiveFloat = 1.0
    entry_atr_length: PositiveInt = 10
    profit_atr_mult: PositiveFloat = 4.0
    exit_atr_mult: float = -1.0
    golden_short_length: PositiveInt = 50
    golden_long_length: PositiveInt = 200
    allow_long: bool = True
    allow_short: bool = True
    enable_long_profit_taker: bool = True
    enable_long_stop: bool = True
    enable_short_profit_taker: bool = True
    enable_short_stop: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class GoldenCrossKeltnerAtrClose(Strategy):
    """Golden-cross filtered Keltner breakout with ATR close exits.

    FMZ index 5784 (Golden-Cross-Keltner-Channel-Trend-Following-Strategy.md).
    Long on ``crossover(close, basis + entry_atr_mult * atr(10))`` with
    ``ema(50) > ema(200)``; short on lower-band crossunder with bearish golden
    cross. Exits via ``strategy.close`` when price hits basis-based ATR profit or
    stop bands.     Unused Pine ``ema(20)/ema(50)`` filter omitted. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    2026-08-21 review: same-bar ATR exit then opposite entry; flip on
    opposite breakout without waiting for ATR close bands.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite breakout (or a same-bar ATR close followed by
    an entry) closes reduce-only first and defers the entry until ``on_position_closed``
    proves the account flat with no pending orders. The added ``stop_loss_pct`` loss exit
    (not in the source; the ATR stop band follows the moving basis) closes reduce-only
    when a completed bar breaches the percentage from the actual average entry price,
    then latches (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: GoldenCrossKeltnerAtrCloseConfig) -> None:
        super().__init__(config)
        if config.golden_short_length >= config.golden_long_length:
            raise ValueError("golden_short_length must be less than golden_long_length")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._basis = SimpleMovingAverage(int(config.ma_length))
        self._entry_atr = _WilderAtr(int(config.entry_atr_length))
        self._exit_atr = _WilderAtr(int(config.ma_length))
        self._golden_short = ExponentialMovingAverage(int(config.golden_short_length))
        self._golden_long = ExponentialMovingAverage(int(config.golden_long_length))
        self._prev_close: float | None = None
        self._prev_entry_long: float | None = None
        self._prev_entry_short: float | None = None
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
        state = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if state is None or self._has_pending():
            return

        close = bar.close.as_double()
        closing = False
        if is_long:
            if (self.config.enable_long_profit_taker and close > state["long_take_profit"]) or (
                self.config.enable_long_stop and close < state["long_stop"]
            ):
                self.close_all_positions(trade_id, reduce_only=True)
                is_long = False
                closing = True

        if is_short:
            if (self.config.enable_short_profit_taker and close < state["short_take_profit"]) or (
                self.config.enable_short_stop and close > state["short_stop"]
            ):
                self.close_all_positions(trade_id, reduce_only=True)
                is_short = False
                closing = True

        side: OrderSide | None = None
        if state["long_entry"] and self.config.allow_long and not is_long:
            side = OrderSide.BUY
        elif state["short_entry"] and self.config.allow_short and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if in_position:
            # Open only after the existing position is actually closed.
            self._deferred_entry = (side, close)
            if not closing:
                self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Check the loss exit from the actual average entry price (restart safe)."""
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
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_close = self._prev_close
        prev_entry_long = self._prev_entry_long
        prev_entry_short = self._prev_entry_short

        self._basis.update_raw(close)
        entry_atr = self._entry_atr.update(high, low, close)
        exit_atr = self._exit_atr.update(high, low, close)
        self._golden_short.update_raw(close)
        self._golden_long.update_raw(close)

        ready = (
            self._basis.initialized
            and entry_atr is not None
            and exit_atr is not None
            and self._golden_short.initialized
            and self._golden_long.initialized
        )
        if not ready:
            self._prev_close = close
            if entry_atr is not None:
                basis = float(self._basis.value)
                mult = float(self.config.entry_atr_mult)
                self._prev_entry_long = basis + mult * entry_atr
                self._prev_entry_short = basis - mult * entry_atr
            return None

        basis = float(self._basis.value)
        entry_band_long = basis + float(self.config.entry_atr_mult) * entry_atr
        entry_band_short = basis - float(self.config.entry_atr_mult) * entry_atr
        long_take = basis + float(self.config.profit_atr_mult) * exit_atr
        long_stop = basis + float(self.config.exit_atr_mult) * exit_atr
        short_take = basis - float(self.config.profit_atr_mult) * exit_atr
        short_stop = basis - float(self.config.exit_atr_mult) * exit_atr
        golden_bull = float(self._golden_short.value) > float(self._golden_long.value)
        golden_bear = float(self._golden_short.value) < float(self._golden_long.value)

        long_entry = False
        short_entry = False
        if trade and prev_close is not None and prev_entry_long is not None and prev_entry_short is not None:
            long_entry = (
                _crossed_over(prev_close, prev_entry_long, close, entry_band_long) and golden_bull
            )
            short_entry = (
                _crossed_under(prev_close, prev_entry_short, close, entry_band_short) and golden_bear
            )

        self._prev_close = close
        self._prev_entry_long = entry_band_long
        self._prev_entry_short = entry_band_short
        return {
            "long_entry": long_entry,
            "short_entry": short_entry,
            "long_take_profit": long_take,
            "long_stop": long_stop,
            "short_take_profit": short_take,
            "short_stop": short_stop,
        }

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
        self._basis.reset()
        self._entry_atr.reset()
        self._exit_atr.reset()
        self._golden_short.reset()
        self._golden_long.reset()
        self._prev_close = None
        self._prev_entry_long = None
        self._prev_entry_short = None
        self._exit_pending = False
        self._deferred_entry = None
