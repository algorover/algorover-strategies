from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, SimpleMovingAverage, Stochastics
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ma-stack-stoch-breakeven-bracket-flip"


class MaStackStochBreakevenBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ltf_bar_spec: str = "1-MINUTE-LAST-EXTERNAL"
    ma_fast_length: PositiveInt = 5
    ma_mid_length: PositiveInt = 10
    ma_slow_length: PositiveInt = 50
    ma_trend_length: PositiveInt = 100
    stoch_length: PositiveInt = 10
    stoch_long_max: PositiveFloat = 70.0
    stoch_short_min: PositiveFloat = 30.0
    take_profit_offset: PositiveFloat = 600.0
    stop_loss_offset: PositiveFloat = 250.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MaStackStochBreakevenBracketFlip(Strategy):
    """Daily MA stack with 1m stochastic and breakeven bracket exits.

    FMZ index 4042 (Multi-Timeframe-Momentum-Trend-Tracking-and-Risk-Management-Quantitative-Trading-Strategy.md).
    Long when open > prior close, price above MA100, MA50 > MA100, MA5 > MA10, and 1m stochastic
  < 70; short mirrors with stochastic > 30. Pine ``tp_points=60000`` / ``sl_points=25000``
    map to 600 / 250 USDT absolute offsets with breakeven at half the take-profit distance.
    Source ``period: 1d`` on ``1-DAY-LAST-EXTERNAL`` plus ``1-MINUTE-LAST-EXTERNAL`` stochastic.

    Strategy Refactor V3: opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (legacy
    ``notional_fraction`` 0.30 maps to ``order_fraction`` 0.30 at venue leverage 1).
    The absolute stop / take-profit / breakeven offsets are anchored to the actual
    average entry price of the cached position and checked on completed signal bars;
    a breach cancels open orders and closes reduce-only through a persistent latch
    until actually flat with nothing pending, with no entry on that path. After a
    restart the bracket is rebuilt from ``avg_px_open`` (breakeven re-arms on the next
    qualifying close); a position without a strategy position record is closed. An
    opposite signal closes reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, avg-fill bracket, exit
    latch and close-then-open flip.
    """

    def __init__(self, config: MaStackStochBreakevenBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.stop_loss_offset < 1.0:
            raise ValueError("stop_loss_offset must be at least 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.ltf_bar_type = BarType.from_str(f"{config.instrument_id}-{config.ltf_bar_spec}")
        self._ma5 = SimpleMovingAverage(int(config.ma_fast_length))
        self._ma10 = SimpleMovingAverage(int(config.ma_mid_length))
        self._ma50 = SimpleMovingAverage(int(config.ma_slow_length))
        self._ma100 = SimpleMovingAverage(int(config.ma_trend_length))
        self._stoch = Stochastics(
            int(config.stoch_length),
            3,
            3,
            ma_type=MovingAverageType.SIMPLE,
            d_method="moving_average",
        )
        self._prev_close: float | None = None
        self._stoch_value = 50.0
        self._breakeven_armed = False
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
        self.request_bars(self.ltf_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.ltf_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.ltf_bar_type:
            self._stoch.handle_bar(data)
            if self._stoch.initialized:
                self._stoch_value = float(self._stoch.value_k)
        if data.bar_type == self.signal_bar_type:
            self._advance_signal(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.ltf_bar_type:
            self._stoch.handle_bar(bar)
            if self._stoch.initialized:
                self._stoch_value = float(self._stoch.value_k)
            return
        if bar.bar_type != self.signal_bar_type:
            return

        long_sig, short_sig = self._advance_signal(bar, trade=True)
        self._trade(bar, long_sig, short_sig)

    def _trade(self, bar: Bar, long_signal: bool, short_signal: bool) -> None:
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
            close=bar.close.as_double(),
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return
        close = bar.close.as_double()
        if long_signal and not is_long:
            side = OrderSide.BUY
        elif short_signal and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._breakeven_armed = False
        if self._deferred_entry is None:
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

    def _stop_hit(
        self, high: float, low: float, *, is_long: bool, close: float | None = None,
    ) -> bool:
        """Absolute bracket from the actual average entry; restart-safe (read from cache).

        The source moves the stop to the entry price once a completed close reaches
        half of the take-profit distance.
        """
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        tp = float(self.config.take_profit_offset)
        sl = float(self.config.stop_loss_offset)
        if is_long:
            if close is not None and close >= entry + tp * 0.5:
                self._breakeven_armed = True
            stop = entry if self._breakeven_armed else entry - sl
            return high >= entry + tp or low <= stop
        if close is not None and close <= entry - tp * 0.5:
            self._breakeven_armed = True
        stop = entry if self._breakeven_armed else entry + sl
        return low <= entry - tp or high >= stop

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance_signal(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        open_px = bar.open.as_double()
        close = bar.close.as_double()
        prev_close = self._prev_close
        self._ma5.update_raw(close)
        self._ma10.update_raw(close)
        self._ma50.update_raw(close)
        self._ma100.update_raw(close)
        self._prev_close = close
        if not all(
            (
                self._ma5.initialized,
                self._ma10.initialized,
                self._ma50.initialized,
                self._ma100.initialized,
                prev_close is not None,
            )
        ):
            return False, False
        if not trade:
            return False, False
        ma5 = float(self._ma5.value)
        ma10 = float(self._ma10.value)
        ma50 = float(self._ma50.value)
        ma100 = float(self._ma100.value)
        stoch = self._stoch_value
        long_sig = (
            open_px > prev_close
            and close > ma100
            and ma50 > ma100
            and ma5 > ma10
            and stoch < float(self.config.stoch_long_max)
        )
        short_sig = (
            open_px < prev_close
            and close < ma100
            and ma50 < ma100
            and ma5 < ma10
            and stoch > float(self.config.stoch_short_min)
        )
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self._breakeven_armed = False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                strategy_size_multiplier=strategy_size_multiplier,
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
        self.unsubscribe_bars(self.ltf_bar_type)

    def on_reset(self) -> None:
        self._prev_close = None
        self._breakeven_armed = False
        self._exit_pending = False
        self._deferred_entry = None
