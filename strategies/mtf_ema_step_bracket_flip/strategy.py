from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

STRATEGY_SLUG = "mtf-ema-step-bracket-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class MtfEmaStepBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf_bar_spec: str = "15-MINUTE-LAST-EXTERNAL"
    fast_ema_length: PositiveInt = 9
    slow_ema_length: PositiveInt = 50
    htf_ema_length: PositiveInt = 100
    stop_loss_pct: PositiveFloat = 0.015
    take_profit_1_pct: PositiveFloat = 0.0075
    take_profit_2_pct: PositiveFloat = 0.015
    breakeven_offset_pct: PositiveFloat = 0.0005
    tp1_fraction: PositiveFloat = 0.25
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfEmaStepBracketFlip(Strategy):
    """Daily EMA cross with 15m HTF filter and stepped percent brackets.

    FMZ index 4036 (Multi-Timeframe-Exponential-Moving-Average-Crossover-Strategy.md).
    Pine step machine with fast EMA 9 / slow 50 and 15m EMA 100 filter. Session
    filters omitted (crypto 24/7). Pine pip brackets converted to 1.5% / 0.75% /
    1.5% preserving SL:TP1:TP2 ratios. Source ``period: 1d`` on 1-DAY-LAST-EXTERNAL
    plus 15-MINUTE HTF feed.

    Changelog 2026-09-26 (Strategy Refactor V3): openings use the shared capital-fraction
    decision with the Runtime exposure snapshot (replacing the balance notional_fraction).
    An opposite signal closes reduce-only first and opens only in ``on_position_closed``
    once flat with nothing pending. Stop/TP2 exits latch reduce-only closes until actually
    flat; the TP1 partial close stays reduce-only. After a restart without bracket state the
    percent brackets are rebuilt from ``avg_px_open``; a position without a strategy
    position record is closed.
    """

    def __init__(self, config: MtfEmaStepBracketFlipConfig) -> None:
        super().__init__(config)
        if config.fast_ema_length >= config.slow_ema_length:
            raise ValueError("fast_ema_length must be less than slow_ema_length")
        if not 0.0 < config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be a fraction between 0 and 1")
        if config.tp1_fraction > 1.0:
            raise ValueError("tp1_fraction must be <= 1")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.htf_bar_type = BarType.from_str(
            f"{config.instrument_id}-{config.htf_bar_spec}",
        )
        self._fast = ExponentialMovingAverage(int(config.fast_ema_length))
        self._slow = ExponentialMovingAverage(int(config.slow_ema_length))
        self._htf_ema = ExponentialMovingAverage(int(config.htf_ema_length))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._prev_htf: float | None = None
        self._htf_value = 0.0
        self._step = 0
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._tp1_price = 0.0
        self._tp2_price = 0.0
        self._tp1_hit = False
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
        self.request_bars(self.htf_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.htf_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.signal_bar_type:
            self._advance_signal(data, trade=False)
        elif data.bar_type == self.htf_bar_type:
            self._advance_htf(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.htf_bar_type:
            self._advance_htf(bar.close.as_double())
            return
        if bar.bar_type != self.signal_bar_type:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short

        risk_hit = False
        if in_position:
            positions = self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
            if not positions:
                # Net position without a strategy position record: exit, do not hold.
                risk_hit = True
            else:
                if self._entry_price <= 0.0:
                    # Restart without bracket state: rebuild from the actual average fill.
                    self._set_brackets(float(positions[0].avg_px_open), long=is_long)
                risk_hit = self._manage_open(long=is_long, high=high, low=low)

        buy_sig, sell_sig = self._advance_signal(bar, trade=True)
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return

        if buy_sig and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._open_long(close)
        elif sell_sig and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._open_short(close)

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._reset_trade_state()
        self._step = 3 if side == OrderSide.BUY else 4
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._is_flat():
            self._clear_brackets()
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        if side == OrderSide.BUY:
            self._open_long(price)
        else:
            self._open_short(price)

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
        self._clear_brackets()
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance_htf(self, close: float) -> None:
        self._htf_ema.update_raw(close)
        if self._htf_ema.initialized:
            self._htf_value = float(self._htf_ema.value)

    def _advance_signal(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        prev_htf = self._prev_htf
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        buy_sig = sell_sig = False
        if self._fast.initialized and self._slow.initialized and self._htf_ema.initialized:
            fast_val = float(self._fast.value)
            slow_val = float(self._slow.value)
            htf = self._htf_value
            cross_up_slow = (
                prev_fast is not None
                and prev_slow is not None
                and _crossed_over(prev_fast, prev_slow, fast_val, slow_val)
            )
            cross_dn_slow = (
                prev_fast is not None
                and prev_slow is not None
                and _crossed_under(prev_fast, prev_slow, fast_val, slow_val)
            )
            cross_up_htf = (
                prev_fast is not None
                and prev_htf is not None
                and _crossed_over(prev_fast, prev_htf, fast_val, htf)
            )
            cross_dn_htf = (
                prev_fast is not None
                and prev_htf is not None
                and _crossed_under(prev_fast, prev_htf, fast_val, htf)
            )
            self._update_step(
                fast_val,
                slow_val,
                htf,
                cross_up_slow,
                cross_dn_slow,
                cross_up_htf,
                cross_dn_htf,
            )
            if trade:
                buy_sig = (
                    self._step == 1
                    and fast_val > slow_val
                    and fast_val > htf
                )
                sell_sig = (
                    self._step == 2
                    and fast_val < slow_val
                    and fast_val < htf
                )
            self._prev_fast = fast_val
            self._prev_slow = slow_val
            self._prev_htf = htf
        return buy_sig, sell_sig

    def _update_step(
        self,
        fast_val: float,
        slow_val: float,
        htf: float,
        cross_up_slow: bool,
        cross_dn_slow: bool,
        cross_up_htf: bool,
        cross_dn_htf: bool,
    ) -> None:
        step = self._step
        if (step == 0 or step == 4) and cross_up_slow and fast_val > htf:
            step = 1
        if (step == 0 or step == 4) and cross_up_htf:
            step = 1
        if step == 3 and cross_up_slow and fast_val > htf:
            step = 3
        if step == 2 and cross_up_slow and fast_val > htf:
            step = 1
        if (step == 0 or step == 3) and cross_dn_slow and fast_val < htf:
            step = 2
        if (step == 0 or step == 3) and cross_dn_htf:
            step = 2
        if step == 4 and cross_dn_slow and fast_val < htf:
            step = 4
        if step == 1 and cross_dn_slow and fast_val < htf:
            step = 2
        self._step = step

    def _manage_open(self, *, long: bool, high: float, low: float) -> bool:
        """Handle TP1 (partial, reduce-only); return True when the stop or TP2 is hit."""
        if self._entry_price <= 0.0:
            return True
        if long:
            if not self._tp1_hit and high >= self._tp1_price:
                self._tp1_hit = True
                self._stop_price = self._entry_price * (
                    1.0 + float(self.config.breakeven_offset_pct)
                )
                self._partial_close(float(self.config.tp1_fraction), OrderSide.SELL)
                self._step = 3
            elif low <= self._stop_price or high >= self._tp2_price:
                self._reset_trade_state()
                return True
        else:
            if not self._tp1_hit and low <= self._tp1_price:
                self._tp1_hit = True
                self._stop_price = self._entry_price * (
                    1.0 - float(self.config.breakeven_offset_pct)
                )
                self._partial_close(float(self.config.tp1_fraction), OrderSide.BUY)
                self._step = 4
            elif high >= self._stop_price or low <= self._tp2_price:
                self._reset_trade_state()
                return True
        return False

    def _set_brackets(self, entry: float, *, long: bool) -> None:
        sl = float(self.config.stop_loss_pct)
        tp1 = float(self.config.take_profit_1_pct)
        tp2 = float(self.config.take_profit_2_pct)
        sign = 1.0 if long else -1.0
        self._entry_price = entry
        self._stop_price = entry * (1.0 - sign * sl)
        self._tp1_price = entry * (1.0 + sign * tp1)
        self._tp2_price = entry * (1.0 + sign * tp2)
        self._tp1_hit = False

    def _open_long(self, entry: float) -> None:
        self._set_brackets(entry, long=True)
        self._step = 3
        if not self._enter(OrderSide.BUY, entry):
            self._clear_brackets()

    def _open_short(self, entry: float) -> None:
        self._set_brackets(entry, long=False)
        self._step = 4
        if not self._enter(OrderSide.SELL, entry):
            self._clear_brackets()

    def _clear_brackets(self) -> None:
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._tp1_price = 0.0
        self._tp2_price = 0.0
        self._tp1_hit = False

    def _reset_trade_state(self) -> None:
        self._clear_brackets()
        self._step = 0

    def _partial_close(self, fraction: float, side: OrderSide) -> None:
        assert self.instrument is not None
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        qty = positions[0].quantity
        reduce_qty = self.instrument.make_qty(abs(float(qty)) * fraction, round_down=True)
        if float(reduce_qty) <= 0.0:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=reduce_qty,
                reduce_only=True,
            ),
        )

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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
        self.unsubscribe_bars(self.htf_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._htf_ema.reset()
        self._prev_fast = None
        self._prev_slow = None
        self._prev_htf = None
        self._htf_value = 0.0
        self._reset_trade_state()
        self._exit_pending = False
        self._deferred_entry = None
