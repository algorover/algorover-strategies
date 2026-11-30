from __future__ import annotations

import math
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


class ApzBandStanceFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    n_periods: PositiveInt = 20
    band_pct: PositiveFloat = 2.0
    trade_reverse: bool = False
    stop_loss_pct: PositiveFloat = 8.0
    max_hold_bars: PositiveInt = 240
    warmup_days: PositiveInt = 10


class ApzBandStanceFlip(Strategy):
    """Adaptive Price Zone sticky stance flip.

    FMZ index 5219 (自适应价格区域反转交易策略Adaptive-Price-Zone-Reversal-Trading-Strategy.md).
    Pine: double-EMA center with double-EMA smoothed range bands; sticky pos=1 when
    ``low < DnBand``, -1 when ``high > UpBand``. Optional ``trade_reverse``.
    Source ``period: 1m`` → ``1-MINUTE-LAST-EXTERNAL``.
    """

    def __init__(self, config: ApzBandStanceFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._smooth = int(math.ceil(math.sqrt(int(config.n_periods))))
        self._val1_inner: float | None = None
        self._val1_outer: float | None = None
        self._val2_inner: float | None = None
        self._val2_outer: float | None = None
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

        if pos_sig == 0:
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_risk_state()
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
        close = bar.close.as_double()
        x_hl = bar.high.as_double() - bar.low.as_double()
        self._val1_inner = ema_next(self._val1_inner, close, self._smooth)
        self._val1_outer = ema_next(self._val1_outer, self._val1_inner, self._smooth)
        self._val2_inner = ema_next(self._val2_inner, x_hl, self._smooth)
        self._val2_outer = ema_next(self._val2_outer, self._val2_inner, self._smooth)
        if self._val1_outer is None or self._val2_outer is None:
            return None

        band = float(self.config.band_pct) * self._val2_outer
        up_band = self._val1_outer + band
        dn_band = self._val1_outer - band
        low = bar.low.as_double()
        high = bar.high.as_double()

        if low < dn_band:
            raw_pos = 1
        elif high > up_band:
            raw_pos = -1
        else:
            raw_pos = self._stance
        self._stance = raw_pos
        if not trade:
            return None

        pos_sig = raw_pos
        if self.config.trade_reverse and raw_pos != 0:
            pos_sig = -raw_pos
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
        assert self.instrument is not None
        current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
        try:
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage), price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=current_equity, current_gross_exposure=current_gross_exposure, reserved_open_order_exposure=reserved_open_order_exposure)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="apz-band-stance-flip", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="apz-band-stance-flip", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "actual_notional": minimums.actual_notional, "quantity": quantity.as_double()})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._val1_inner = None
        self._val1_outer = None
        self._val2_inner = None
        self._val2_outer = None
        self._stance = 0
        self._clear_risk_state()
