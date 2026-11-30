from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


STRATEGY_SLUG = "mtf-rsi-ema-cross-momentum-flip"


class MtfRsiEmaCrossMomentumFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    daily_bar_spec: str = "1-DAY-LAST-EXTERNAL"
    weekly_bar_spec: str = "1-WEEK-LAST-EXTERNAL"
    rsi_length: PositiveInt = 14
    daily_rsi_buy: PositiveFloat = 55.0
    daily_rsi_sell: PositiveFloat = 45.0
    weekly_rsi_buy: PositiveFloat = 55.0
    weekly_rsi_sell: PositiveFloat = 45.0
    ema1_length: PositiveInt = 39
    ema2_length: PositiveInt = 63
    ema3_length: PositiveInt = 102
    ema4_length: PositiveInt = 165
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfRsiEmaCrossMomentumFlip(Strategy):
    """EMA cross entries filtered by daily and weekly RSI with layered exits.

    FMZ index 4052 (Multi-Timeframe-RSI-EMA-Crossover-Momentum-Quantitative-Strategy.md).
    Buy on EMA13/21 crossover with daily and weekly RSI above 55; sell on crossunder
    with RSI below 45. Separate exits via EMA13/34 cross or price vs EMA55.
    Source ``period: 3h`` (Binance unsupported) → ``1-HOUR-LAST-EXTERNAL``; signal
    EMA lengths scaled ×3 (180m/60m) to preserve Pine 3h lookback windows.
    2026-08-18: apply TF-remap length scaling (was literal 13/21/34/55).

    One net position. Opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (``order_fraction``
    0.3 at leverage 1 replaces the source ``notional_fraction`` 0.3). An opposite
    signal closes the open position reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. Added V3
    loss exit: ``stop_loss_pct`` from the actual average entry (``avg_px_open``) on
    completed bars; a hit, or a net position without a strategy position record,
    cancels open orders and latches reduce-only closing until flat with nothing
    pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    added percent stop from the actual average entry, exit latch.
    """

    def __init__(self, config: MtfRsiEmaCrossMomentumFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.daily_bar_type = _derive_bar_type(config.instrument_id, config.daily_bar_spec)
        self.weekly_bar_type = _derive_bar_type(config.instrument_id, config.weekly_bar_spec)
        self._daily_rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._weekly_rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._daily_rsi_value: float | None = None
        self._weekly_rsi_value: float | None = None
        self._ema1 = ExponentialMovingAverage(int(config.ema1_length))
        self._ema2 = ExponentialMovingAverage(int(config.ema2_length))
        self._ema3 = ExponentialMovingAverage(int(config.ema3_length))
        self._ema4 = ExponentialMovingAverage(int(config.ema4_length))
        self._prev_ema1: float | None = None
        self._prev_ema2: float | None = None
        self._prev_ema3: float | None = None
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
        self.request_bars(self.daily_bar_type, start=start)
        self.request_bars(self.weekly_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.daily_bar_type)
        self.subscribe_bars(self.weekly_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.daily_bar_type:
            self._advance_htf_rsi(data, daily=True)
        elif data.bar_type == self.weekly_bar_type:
            self._advance_htf_rsi(data, daily=False)
        elif data.bar_type == self.signal_bar_type:
            self._advance_signal(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.daily_bar_type:
            self._advance_htf_rsi(bar, daily=True)
            return
        if bar.bar_type == self.weekly_bar_type:
            self._advance_htf_rsi(bar, daily=False)
            return
        if bar.bar_type != self.signal_bar_type:
            return

        close = bar.close.as_double()
        signals = self._advance_signal(bar, trade=True)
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
        if signals is None:
            return

        # Source layered exits run before entries on the same bar.
        closing = (is_long and signals["exit_long"]) or (is_short and signals["exit_short"])
        if closing:
            is_long = is_short = False

        side = None
        if self._has_pending():
            pass
        elif signals["buy"]:
            if not is_long:
                side = OrderSide.BUY
        elif signals["sell"]:
            if not is_short:
                side = OrderSide.SELL
        if side is None:
            if closing:
                self.close_all_positions(trade_id, reduce_only=True)
            return
        if in_position:
            # Close the current position first; open only once actually flat.
            self._deferred_entry = (side, close)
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
        """Percent stop from the actual average entry price, checked on completed bars."""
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
        # Scaled by 100 to avoid float boundary misses.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance_htf_rsi(self, bar: Bar, *, daily: bool) -> None:
        close = bar.close.as_double()
        if daily:
            self._daily_rsi.update_raw(close)
            if self._daily_rsi.initialized:
                self._daily_rsi_value = float(self._daily_rsi.value) * 100.0
        else:
            self._weekly_rsi.update_raw(close)
            if self._weekly_rsi.initialized:
                self._weekly_rsi_value = float(self._weekly_rsi.value) * 100.0

    def _advance_signal(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        if self._daily_rsi_value is None or self._weekly_rsi_value is None:
            return None

        close = bar.close.as_double()
        prev1 = self._prev_ema1
        prev2 = self._prev_ema2
        prev3 = self._prev_ema3

        self._ema1.update_raw(close)
        self._ema2.update_raw(close)
        self._ema3.update_raw(close)
        self._ema4.update_raw(close)
        if not all(x.initialized for x in (self._ema1, self._ema2, self._ema3, self._ema4)):
            return None

        ema1 = float(self._ema1.value)
        ema2 = float(self._ema2.value)
        ema3 = float(self._ema3.value)
        ema4 = float(self._ema4.value)

        buy = sell = exit_long = exit_short = False
        if prev1 is not None and prev2 is not None and prev3 is not None:
            buy = (
                _crossed_over(prev1, prev2, ema1, ema2)
                and self._daily_rsi_value > float(self.config.daily_rsi_buy)
                and self._weekly_rsi_value > float(self.config.weekly_rsi_buy)
            )
            sell = (
                _crossed_under(prev1, prev2, ema1, ema2)
                and self._daily_rsi_value < float(self.config.daily_rsi_sell)
                and self._weekly_rsi_value < float(self.config.weekly_rsi_sell)
            )
            exit_long = _crossed_under(prev1, prev3, ema1, ema3) or close < ema4
            exit_short = _crossed_over(prev1, prev3, ema1, ema3) or close > ema4

        self._prev_ema1 = ema1
        self._prev_ema2 = ema2
        self._prev_ema3 = ema3
        if not trade:
            return None
        return {"buy": buy, "sell": sell, "exit_long": exit_long, "exit_short": exit_short}

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self.unsubscribe_bars(self.daily_bar_type)
        self.unsubscribe_bars(self.weekly_bar_type)

    def on_reset(self) -> None:
        self._daily_rsi.reset()
        self._weekly_rsi.reset()
        self._daily_rsi_value = None
        self._weekly_rsi_value = None
        self._ema1.reset()
        self._ema2.reset()
        self._ema3.reset()
        self._ema4.reset()
        self._prev_ema1 = None
        self._prev_ema2 = None
        self._prev_ema3 = None
        self._exit_pending = False
        self._deferred_entry = None
