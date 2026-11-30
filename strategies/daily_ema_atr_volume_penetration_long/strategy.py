from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class DailyEmaAtrVolumePenetrationLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast: PositiveInt = 10
    ema_mid: PositiveInt = 50
    ema_slow: PositiveInt = 100
    atr_period: PositiveInt = 10
    volume_ema_period: PositiveInt = 12
    atr_tp_mult: PositiveFloat = 3.0
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.33
    warmup_days: PositiveInt = 150


class DailyEmaAtrVolumePenetrationLong(Strategy):
    """Daily EMA stack, ATR penetration, volume and candle long with ATR brackets.

    FMZ index 5371 (Trend-Momentum-Penetration-Indicator-Trading-Strategy.md).
    Executable Pine on daily data: enter long when ``ema50 > ema100``,
    ``close > ema10 + atr``, ``close > open``, and ``volume > ema(volume, 12)``;
    stop at ``ema10 - atr``, take profit at ``ema10 + 3*atr``. Pine risk-based
    sizing replaced by managed capital fractions. Source ``request.security(..., \"D\", ...)``
    on a ``3d`` chart → ``1-DAY-LAST-EXTERNAL``.
    Review 2026-08-21: only set ``_in_trade`` after a successful entry submit.
    """

    def __init__(self, config: DailyEmaAtrVolumePenetrationLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema10 = ExponentialMovingAverage(int(config.ema_fast))
        self._ema50 = ExponentialMovingAverage(int(config.ema_mid))
        self._ema100 = ExponentialMovingAverage(int(config.ema_slow))
        self._atr = AverageTrueRange(int(config.atr_period))
        self._vol_ema = ExponentialMovingAverage(int(config.volume_ema_period))
        self._exit_pending = False
        self._in_trade = False
        self._stop_price = 0.0
        self._take_profit = 0.0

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
        entry = self._advance(bar, trade=True)
        if self._has_pending():
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long:
            if (self._exit_pending or not self._in_trade
                    or bar.low.as_double() <= self._stop_price
                    or bar.high.as_double() >= self._take_profit):
                self._exit_pending = True
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._clear_trade()
        if entry:
            close = bar.close.as_double()
            if 0.0 < entry["stop"] < close and self._enter(OrderSide.BUY, close):
                self._stop_price = entry["stop"]
                self._take_profit = entry["take_profit"]
                self._in_trade = True

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float] | bool | None:
        close = bar.close.as_double()
        open_px = bar.open.as_double()
        volume = float(bar.volume)
        self._ema10.update_raw(close)
        self._ema50.update_raw(close)
        self._ema100.update_raw(close)
        self._atr.update_raw(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        self._vol_ema.update_raw(volume)
        if not all(
            x.initialized
            for x in (self._ema10, self._ema50, self._ema100, self._atr, self._vol_ema)
        ):
            return None
        ema10 = float(self._ema10.value)
        ema50 = float(self._ema50.value)
        ema100 = float(self._ema100.value)
        atr = float(self._atr.value)
        ema_plus_atr = ema10 + atr
        ema_minus_atr = ema10 - atr
        ema_plus_atr_tp = ema10 + atr * float(self.config.atr_tp_mult)
        entry_ok = (
            ema50 > ema100
            and close > ema_plus_atr
            and close > open_px
            and volume > float(self._vol_ema.value)
        )
        if not trade:
            return None
        if not entry_ok:
            return False
        return {"stop": ema_minus_atr, "take_profit": ema_plus_atr_tp}

    def _clear_trade(self) -> None:
        self._exit_pending = False
        self._in_trade = False
        self._stop_price = 0.0
        self._take_profit = 0.0

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        qty = self._qty(price)
        if qty is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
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
                strategy_slug="daily-ema-atr-volume-penetration-long", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="daily-ema-atr-volume-penetration-long", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema10.reset()
        self._ema50.reset()
        self._ema100.reset()
        self._atr.reset()
        self._vol_ema.reset()
        self._clear_trade()
