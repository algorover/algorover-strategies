from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection


class AcMomentumStanceFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length_slow: PositiveInt = 34
    length_fast: PositiveInt = 5
    trade_reverse: bool = False
    stop_loss_pct: PositiveFloat = 8.0
    max_hold_bars: PositiveInt = 20
    warmup_days: PositiveInt = 120


class AcMomentumStanceFlip(Strategy):
    """Accelerator Oscillator momentum sticky stance flip.

    FMZ index 4367 (威廉指标的精妙震荡器AC回测策略AC-Backtest-Strategy-of-Williams-Indicator.md).
    Executable Pine: AC = (SMA(hl2,5)-SMA(hl2,34)) - SMA(that diff,5); long while AC rises,
    short while AC falls; sticky on flat. Distinct from AC sign stance (index 3054).
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: AcMomentumStanceFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sma_fast = SimpleMovingAverage(int(config.length_fast))
        self._sma_slow = SimpleMovingAverage(int(config.length_slow))
        self._ac_sma = SimpleMovingAverage(int(config.length_fast))
        self._prev_ac: float | None = None
        self._stance = 0
        self._entry_price = 0.0
        self._hold_bars = 0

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
        pos_sig = self._advance(bar, trade=True)
        if pos_sig is None or self._has_pending():
            return

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._flatten_if_risk_exit(close, is_long=is_long, is_short=is_short):
            return

        if pos_sig == 1 and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_risk_state()
            self._enter(OrderSide.BUY, close)
        elif pos_sig == -1 and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_risk_state()
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> int | None:
        hl2 = (bar.high.as_double() + bar.low.as_double()) / 2.0
        self._sma_fast.update_raw(hl2)
        self._sma_slow.update_raw(hl2)
        if not (self._sma_fast.initialized and self._sma_slow.initialized):
            return None

        ao = float(self._sma_fast.value) - float(self._sma_slow.value)
        self._ac_sma.update_raw(ao)
        if not self._ac_sma.initialized:
            return None

        ac = ao - float(self._ac_sma.value)
        if self._prev_ac is not None:
            if ac > self._prev_ac:
                raw_pos = 1
            elif ac < self._prev_ac:
                raw_pos = -1
            else:
                raw_pos = self._stance
            self._stance = raw_pos
        self._prev_ac = ac

        if not trade:
            return None

        pos_sig = self._stance
        if pos_sig == 0:
            return None
        if self.config.trade_reverse:
            pos_sig = -pos_sig
        return pos_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _mark_entry(self, price: float) -> None:
        self._entry_price = float(price)
        self._hold_bars = 0

    def _clear_risk_state(self) -> None:
        self._entry_price = 0.0
        self._hold_bars = 0

    def _risk_exit(self, close: float, *, is_long: bool) -> bool:
        if self._entry_price <= 0.0 or close <= 0.0:
            return False
        stop_ratio = float(self.config.stop_loss_pct) / 100.0
        if is_long:
            stop_hit = close <= self._entry_price * (1.0 - stop_ratio)
        else:
            stop_hit = close >= self._entry_price * (1.0 + stop_ratio)
        return stop_hit or self._hold_bars >= int(self.config.max_hold_bars)

    def _flatten_if_risk_exit(self, close: float, *, is_long: bool, is_short: bool) -> bool:
        if not (is_long or is_short):
            return False
        self._hold_bars += 1
        if not self._risk_exit(close, is_long=is_long):
            return False
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._clear_risk_state()
        return True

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
            self._mark_entry(price)

    def _qty(self, price: float):
        current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
        assert self.instrument is not None
        try:
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None),
                min_notional=(self.instrument.min_notional.as_double() if self.instrument.min_notional else None),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="ac-momentum-stance-flip", error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="ac-momentum-stance-flip",
            instrument_id=str(self.config.instrument_id),
            context={"initial_capital": decision.initial_capital, "leverage": decision.leverage,
                     "order_fraction": decision.order_fraction, "target_notional": decision.target_notional,
                     "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._sma_fast.reset()
        self._sma_slow.reset()
        self._ac_sma.reset()
        self._prev_ac = None
        self._stance = 0
        self._clear_risk_state()
