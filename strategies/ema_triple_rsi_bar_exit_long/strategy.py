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
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


STRATEGY_SLUG = "ema-triple-rsi-bar-exit-long"


class EmaTripleRsiBarExitLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_a_length: PositiveInt = 10
    ema_b_length: PositiveInt = 20
    ema_c_length: PositiveInt = 100
    rsi_length: PositiveInt = 14
    rsi_exit_overbought: PositiveFloat = 70.0
    rsi_exit_oversold: PositiveFloat = 30.0
    close_after_bars: PositiveInt = 24
    close_after_bars_enabled: bool = True
    allow_long: bool = True
    allow_short: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaTripleRsiBarExitLong(Strategy):
    """Triple EMA cross entries with RSI and optional bar-count exits.

    FMZ index 5400 (趋势跟踪EMA和RSI策略Trend-Following-EMA-and-RSI-Strategy.md).
    Long on ``crossover(EMA-A, EMA-B)`` with EMA-A above EMA-C and bullish candle;
    close on RSI above 70 or after N bars in profit. Short path exists in Pine but
    defaults off (``showShort=false``). Source ``period: 2h`` →
    ``2-HOUR-LAST-EXTERNAL``. Nautilus RSI scaled to Pine 0–100 for thresholds.
    2026-08-21 review: bar-in-trade counter starts at 0 on entry bar to match Pine
    ``nPastBars`` (was off-by-one from setting 1 then incrementing next bar).

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite entry (only possible with ``allow_short``)
    closes the open position reduce-only first and opens only from
    ``on_position_closed`` once flat with no pending orders. The added ``stop_loss_pct``
    loss exit (not in the source) closes reduce-only when a completed bar breaches the
    percentage from the actual average entry price, then latches (cancel open orders,
    keep closing) until flat with nothing pending. After a restart the stop is rebuilt
    from the cache position ``avg_px_open`` and the bar-exit reference price is restored
    from it.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: EmaTripleRsiBarExitLongConfig) -> None:
        super().__init__(config)
        if config.ema_a_length >= config.ema_b_length:
            raise ValueError("ema_a_length must be less than ema_b_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_a = ExponentialMovingAverage(int(config.ema_a_length))
        self._ema_b = ExponentialMovingAverage(int(config.ema_b_length))
        self._ema_c = ExponentialMovingAverage(int(config.ema_c_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._prev_a: float | None = None
        self._prev_b: float | None = None
        self._bars_in_trade = 0
        self._entry_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None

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
        close = bar.close.as_double()
        open_px = bar.open.as_double()
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short

        if in_position:
            self._bars_in_trade += 1
        else:
            self._bars_in_trade = 0
            self._entry_price = 0.0

        signals = self._advance(bar, trade=True)

        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
            self._bars_in_trade = 0
            self._entry_price = 0.0

        if signals is None:
            return

        exit_long = signals["exit_long"]
        exit_short = signals["exit_short"]
        if self.config.close_after_bars_enabled and self._entry_price > 0.0:
            if is_long and self._bars_in_trade >= int(self.config.close_after_bars) and close > self._entry_price:
                exit_long = True
            if is_short and self._bars_in_trade >= int(self.config.close_after_bars) and close < self._entry_price:
                exit_short = True

        if is_long and exit_long:
            self.close_all_positions(instrument_id, reduce_only=True)
            self._bars_in_trade = 0
            self._entry_price = 0.0
            return
        if is_short and exit_short:
            self.close_all_positions(instrument_id, reduce_only=True)
            self._bars_in_trade = 0
            self._entry_price = 0.0
            return

        if self._has_pending():
            return

        side: OrderSide | None = None
        if self.config.allow_long and signals["entry_long"] and not is_long:
            side = OrderSide.BUY
        elif self.config.allow_short and signals["entry_short"] and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close, open_px)
            self.close_all_positions(instrument_id, reduce_only=True)
            return
        self._open(side, close, open_px)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, open_px = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price, open_px)

    def _open(self, side: OrderSide, price: float, open_px: float) -> None:
        if self._enter(side, price):
            self._entry_price = open_px
            self._bars_in_trade = 0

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
        """Loss exit from the actual average fill; rebuilt from the cache after a restart."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        if self._entry_price <= 0.0:
            # Restart: restore the bar-exit reference from the actual average fill.
            self._entry_price = entry
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        open_px = bar.open.as_double()
        prev_a = self._prev_a
        prev_b = self._prev_b
        self._ema_a.update_raw(close)
        self._ema_b.update_raw(close)
        self._ema_c.update_raw(close)
        self._rsi.update_raw(close)
        if not all(x.initialized for x in (self._ema_a, self._ema_b, self._ema_c, self._rsi)):
            return None
        a_val = float(self._ema_a.value)
        b_val = float(self._ema_b.value)
        c_val = float(self._ema_c.value)
        rsi_val = float(self._rsi.value) * 100.0
        self._prev_a = a_val
        self._prev_b = b_val
        if not trade or prev_a is None or prev_b is None:
            return None
        entry_long = (
            _crossed_over(prev_a, prev_b, a_val, b_val) and a_val > c_val and close > open_px
        )
        entry_short = (
            _crossed_under(prev_a, prev_b, a_val, b_val) and a_val < c_val and close < open_px
        )
        exit_long = rsi_val > float(self.config.rsi_exit_overbought)
        exit_short = rsi_val < float(self.config.rsi_exit_oversold)
        return {
            "entry_long": entry_long,
            "entry_short": entry_short,
            "exit_long": exit_long,
            "exit_short": exit_short,
        }

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
        """Size an opening from the Runtime snapshot; never assume zero exposure."""
        instrument = self.instrument
        assert instrument is not None
        config = self.config
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [config.instrument_id], fallback_price=price,
            )
            decision = capital_fraction_decision(
                initial_capital=config.initial_capital,
                leverage=config.leverage,
                order_fraction=config.order_fraction,
                max_total_exposure_fraction=config.max_total_exposure_fraction,
                max_equivalent_leverage=config.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(instrument.multiplier),
                min_quantity=(
                    float(instrument.min_quantity) if instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(instrument.min_notional) if instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(config.instrument_id),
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
        self._ema_a.reset()
        self._ema_b.reset()
        self._ema_c.reset()
        self._rsi.reset()
        self._prev_a = None
        self._prev_b = None
        self._bars_in_trade = 0
        self._entry_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
