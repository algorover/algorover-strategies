from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _PeterbolicTsr:
    """Pine TSR() state machine from Peterbolic SAR source."""

    def __init__(self) -> None:
        self.uptrend = True
        self.EP: float | None = None
        self.SP: float | None = None
        self.TP: float | None = None
        self.setup: float | None = None
        self.trigger: float | None = None
        self.since_extreme = 0
        self.since_setup = 0
        self._prev_extreme_candle = False
        self._prev_setup_candle = False
        self._first = True

    def on_bar(self, high: float, low: float, close: float) -> tuple[bool, bool]:
        trigger_candle = False
        extreme_candle = False
        setup_candle = False

        if self._first:
            self.EP = high
            self.SP = low
            self.setup = low
            self._first = False
            return False, self.uptrend

        if self._prev_extreme_candle:
            self.trigger = None
        if self._prev_setup_candle:
            self.setup = None

        waiting_for_setup = not extreme_candle and self.SP is not None
        waiting_for_trigger = self.TP is not None

        if waiting_for_trigger:
            self.since_setup += 1
            self.trigger = self.TP
        if waiting_for_setup:
            self.since_extreme += 1
            self.setup = self.SP

        if self.uptrend:
            if extreme_candle:
                self.EP = high
                self.SP = low
            elif self.EP is not None:
                if high > self.EP:
                    extreme_candle = True
                    self.EP = high
                    self.SP = low
                    self.since_extreme = 0
                    self.since_setup = 0
                elif waiting_for_setup and self.SP is not None and close < self.SP:
                    setup_candle = True
                    self.SP = None
                    self.TP = low
            if waiting_for_trigger and self.TP is not None:
                if low < self.TP:
                    trigger_candle = True
                    extreme_candle = True
                    self.EP = low
                    self.SP = high
                    self.TP = None
                    self.uptrend = False
                    self.since_extreme = 0
                    self.since_setup = 0
                elif extreme_candle:
                    self.TP = None
                    self.trigger = None
        else:
            if extreme_candle:
                self.EP = low
                self.SP = high
            elif self.EP is not None:
                if low < self.EP:
                    extreme_candle = True
                    self.EP = low
                    self.SP = high
                    self.since_extreme = 0
                    self.since_setup = 0
                elif waiting_for_setup and self.SP is not None and close > self.SP:
                    setup_candle = True
                    self.SP = None
                    self.TP = high
            if waiting_for_trigger and self.TP is not None:
                if high > self.TP:
                    trigger_candle = True
                    extreme_candle = True
                    self.EP = high
                    self.SP = low
                    self.TP = None
                    self.uptrend = True
                    self.since_extreme = 0
                    self.since_setup = 0
                elif extreme_candle:
                    self.TP = None
                    self.trigger = None

        self._prev_extreme_candle = extreme_candle
        self._prev_setup_candle = setup_candle
        return trigger_candle, self.uptrend

    def reset(self) -> None:
        self.__init__()


STRATEGY_SLUG = "peterbolic-sar-trigger-flip"


class PeterbolicSarTriggerFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class PeterbolicSarTriggerFlip(Strategy):
    """Peterbolic SAR trigger flips with same-bar exit then entry.

    FMZ index 3395 (PB-SAR-Backtest-Strategy-with-Elastic-Stop-Loss.md). Pine
    ``buytrigger = TC and up`` / ``selltrigger = TC and not up``; on buy trigger
    ``strategy.exit`` short then ``strategy.entry`` long; symmetric for sell.
    Source ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``.
    Review 2026-08-14: drop extra bar-count gate; TSR runs from Pine bar 2 onward.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and exposure gate, percent stop
    from the actual average entry with an exit latch, reduce-only reversals.
    """

    def __init__(self, config: PeterbolicSarTriggerFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_bar_type = config.bar_type
        self._tsr = _PeterbolicTsr()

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
        # A reversal that could not open before the next bar is stale; the new bar decides.
        self._deferred_entry = None
        buy_trigger, sell_trigger = self._advance(bar, trade=True)
        if self._risk_exit(bar):
            return
        if self._has_pending() or not (buy_trigger or sell_trigger):
            return
        close = bar.close.as_double()
        # Source exits the opposite side then enters; the close is reduce-only and the
        # new side opens only once flat with nothing pending.
        if buy_trigger:
            self._reverse_to(OrderSide.BUY, close)
        elif sell_trigger:
            self._reverse_to(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trigger_candle, uptrend = self._tsr.on_bar(high, low, close)

        buy_trigger = trigger_candle and uptrend
        sell_trigger = trigger_candle and not uptrend
        return buy_trigger, sell_trigger

    def _is_in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )

    def _risk_exit(self, bar: Bar) -> bool:
        """Run the percent stop and exit latch; True while the exit is still in progress."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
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
        """Percent stop from the actual average entry, checked on a completed bar."""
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

    def _reverse_to(self, side: OrderSide, price: float) -> None:
        """Open from flat, or close the opposite position first and open once flat."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            # Close reduce-only first; the new side opens only once flat with nothing pending.
            self._deferred_entry = (side, price)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        self._try_deferred_entry()

    def on_order_canceled(self, event) -> None:
        self._try_deferred_entry()

    def _try_deferred_entry(self) -> None:
        deferred = self._deferred_entry
        if deferred is None or self._exit_pending:
            return
        if self._is_in_position() or self._has_pending():
            return
        self._deferred_entry = None
        side, price = deferred
        self._enter(side, price)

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

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._tsr.reset()
