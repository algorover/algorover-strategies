from __future__ import annotations

import math
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class LoftKalmanMartingaleMultiTpFlipConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    kalman_gain: PositiveFloat = 100.0
    stop_percent_max: PositiveFloat = 5.0
    stop_percent_min: PositiveFloat = 1.0
    approach_decrease_step: PositiveFloat = 0.001
    price_deviation: PositiveFloat = 3.0
    profit_deviation: PositiveFloat = 1.0
    max_order_count: PositiveInt = 4
    max_take_profit_pct: PositiveFloat = 25.0
    tp1_pct: PositiveFloat = 1.0
    tp1_qty_pct: PositiveFloat = 40.0
    tp2_pct: PositiveFloat = 3.0
    tp2_qty_pct: PositiveFloat = 30.0
    tp3_pct: PositiveFloat = 5.0
    tp3_qty_pct: PositiveFloat = 30.0
    safe_stop_after_tp2_pct: PositiveFloat = 0.2
    use_safe_stop_after_tp2: bool = True
    allow_long: bool = True
    allow_short: bool = True
    notional_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 30


class LoftKalmanMartingaleMultiTpFlip(Strategy):
    """Kalman sliding-stop regime flip with martingale sizing and staged take-profit.

    FMZ index 5246 (Adaptive-Stop-Loss-Rail-Strategy.md / Loft Strategy V4). Kalman
    filter drives a percent stop rail; regime toggles on kf crossing stopLine. Martingale
    scales notional after losing flips; three partial take-profits plus optional breakeven
    safe stop after TP2. Pine ``maxOrderQty=1.0`` contradicts ``baseOrderQty=100`` — port
    uses ``notional_fraction`` without that cap. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.

    Changelog 2026-08-20: fix inverted flip PnL gate for martingale scaling.
    """

    def __init__(self, config: LoftKalmanMartingaleMultiTpFlipConfig) -> None:
        super().__init__(config)
        if config.notional_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._kf: float | None = None
        self._velo = 0.0
        self._regime_long = True
        self._stop_percent = float(config.stop_percent_max)
        self._stop_loss_line = 0.0
        self._stopped_out_long = False
        self._stopped_out_short = False
        self._order_scale = 1.0
        self._tp1 = float(config.tp1_pct)
        self._tp2 = float(config.tp2_pct)
        self._tp3 = float(config.tp3_pct)
        self._is_take_tp1 = False
        self._is_take_tp2 = False
        self._is_take_tp3 = False
        self._last_flip_profitable = True
        self._entry_price = 0.0
        self._safe_stop_price = 0.0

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
            self._update_kalman(bar_close=data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if is_long or is_short:
            self._manage_partial_exits(is_long=is_long, is_short=is_short, close=close, high=high, low=low)

        prev_regime = self._regime_long
        self._update_kalman(bar_close=close)
        buy_signal = self._regime_long and not self._stopped_out_long
        sell_signal = not self._regime_long and not self._stopped_out_short

        if buy_signal or sell_signal:
            self._is_take_tp1 = False
            self._is_take_tp2 = False
            self._is_take_tp3 = False

        if self._has_pending():
            return

        if self.config.allow_long and self.config.allow_short:
            if buy_signal and not sell_signal:
                if is_short:
                    self._record_flip_result(is_short=True, close=close)
                    self.close_all_positions(trade_id, reduce_only=True)
                    self._reset_trade_flags()
                if not self.portfolio.is_net_long(trade_id):
                    self._scale_order_qty()
                    self._enter(OrderSide.BUY, close)
                self._stopped_out_long = True
                self._stopped_out_short = False
            elif sell_signal and not buy_signal:
                if is_long:
                    self._record_flip_result(is_short=False, close=close)
                    self.close_all_positions(trade_id, reduce_only=True)
                    self._reset_trade_flags()
                if not self.portfolio.is_net_short(trade_id):
                    self._scale_order_qty()
                    self._enter(OrderSide.SELL, close)
                self._stopped_out_long = False
                self._stopped_out_short = True
        elif prev_regime != self._regime_long:
            self._last_flip_profitable = True
            self._order_scale = 1.0
            self._tp1 = float(self.config.tp1_pct)
            self._tp2 = float(self.config.tp2_pct)
            self._tp3 = float(self.config.tp3_pct)

    def _update_kalman(self, bar_close: float) -> None:
        gain = float(self.config.kalman_gain)
        prev_kf = self._kf if self._kf is not None else bar_close
        dk = bar_close - prev_kf
        smooth = prev_kf + dk * math.sqrt(gain / 10000.0 * 2.0)
        self._velo = self._velo + gain / 10000.0 * dk
        self._kf = smooth + self._velo
        kf = self._kf

        prev_regime = self._regime_long
        prev_stop = self._stop_loss_line

        if self._regime_long:
            stop_line = kf - kf * (self._stop_percent / 100.0)
            if prev_regime and prev_stop > 0.0 and stop_line <= prev_stop:
                stop_line = prev_stop
            elif prev_regime:
                self._stop_percent = max(
                    float(self.config.stop_percent_min),
                    self._stop_percent - float(self.config.approach_decrease_step),
                )
                stop_line = kf - kf * (self._stop_percent / 100.0)
            if kf < stop_line:
                self._regime_long = False
                self._stop_percent = float(self.config.stop_percent_max)
                stop_line = kf + kf * (self._stop_percent / 100.0)
        else:
            stop_line = kf + kf * (self._stop_percent / 100.0)
            if not prev_regime and prev_stop > 0.0 and stop_line >= prev_stop:
                stop_line = prev_stop
            elif not prev_regime:
                self._stop_percent = max(
                    float(self.config.stop_percent_min),
                    self._stop_percent - float(self.config.approach_decrease_step),
                )
                stop_line = kf + kf * (self._stop_percent / 100.0)
            if kf > stop_line:
                self._regime_long = True
                self._stop_percent = float(self.config.stop_percent_max)
                stop_line = kf - kf * (self._stop_percent / 100.0)

        self._stop_loss_line = stop_line

    def _scale_order_qty(self) -> None:
        if not self._last_flip_profitable:
            self._order_scale *= float(self.config.price_deviation)
            max_scale = float(self.config.price_deviation) ** (
                int(self.config.max_order_count) - 1
            )
            if self._order_scale > max_scale:
                self._order_scale = 1.0
                self._tp1 = float(self.config.tp1_pct)
                self._tp2 = float(self.config.tp2_pct)
                self._tp3 = float(self.config.tp3_pct)
            else:
                self._tp1 = min(
                    self._tp1 * float(self.config.profit_deviation),
                    float(self.config.max_take_profit_pct),
                )
                self._tp2 = min(
                    self._tp2 * float(self.config.profit_deviation),
                    float(self.config.max_take_profit_pct),
                )
                self._tp3 = min(
                    self._tp3 * float(self.config.profit_deviation),
                    float(self.config.max_take_profit_pct),
                )
        else:
            self._order_scale = 1.0
            self._tp1 = float(self.config.tp1_pct)
            self._tp2 = float(self.config.tp2_pct)
            self._tp3 = float(self.config.tp3_pct)

    def _record_flip_result(self, *, is_short: bool, close: float) -> None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            self._last_flip_profitable = True
            return
        avg_px = float(positions[0].avg_px_open)
        if is_short:
            self._last_flip_profitable = close < avg_px
        else:
            self._last_flip_profitable = close > avg_px

    def _manage_partial_exits(
        self,
        *,
        is_long: bool,
        is_short: bool,
        close: float,
        high: float,
        low: float,
    ) -> None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return
        avg_px = float(positions[0].avg_px_open)
        if self._entry_price <= 0.0:
            self._entry_price = avg_px

        if is_long:
            tp1 = avg_px * (1.0 + self._tp1 / 100.0)
            tp2 = avg_px * (1.0 + self._tp2 / 100.0)
            tp3 = avg_px * (1.0 + self._tp3 / 100.0)
            if close > tp1 and self._tp1 > 0.0 and not self._is_take_tp1:
                self._close_fraction(float(self.config.tp1_qty_pct) / 100.0)
                self._is_take_tp1 = True
            if close > tp2 and self._tp2 > 0.0 and not self._is_take_tp2:
                self._close_fraction(float(self.config.tp2_qty_pct) / 100.0)
                self._is_take_tp2 = True
                if self.config.use_safe_stop_after_tp2:
                    self._safe_stop_price = avg_px * (
                        1.0 + float(self.config.safe_stop_after_tp2_pct) / 100.0
                    )
            if close > tp3 and self._tp3 > 0.0 and not self._is_take_tp3:
                self._close_fraction(float(self.config.tp3_qty_pct) / 100.0)
                self._is_take_tp3 = True
            if self._safe_stop_price > 0.0 and low <= self._safe_stop_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_trade_flags()
        elif is_short:
            tp1 = avg_px * (1.0 - self._tp1 / 100.0)
            tp2 = avg_px * (1.0 - self._tp2 / 100.0)
            tp3 = avg_px * (1.0 - self._tp3 / 100.0)
            if close < tp1 and self._tp1 > 0.0 and not self._is_take_tp1:
                self._close_fraction(float(self.config.tp1_qty_pct) / 100.0)
                self._is_take_tp1 = True
            if close < tp2 and self._tp2 > 0.0 and not self._is_take_tp2:
                self._close_fraction(float(self.config.tp2_qty_pct) / 100.0)
                self._is_take_tp2 = True
                if self.config.use_safe_stop_after_tp2:
                    self._safe_stop_price = avg_px * (
                        1.0 - float(self.config.safe_stop_after_tp2_pct) / 100.0
                    )
            if close < tp3 and self._tp3 > 0.0 and not self._is_take_tp3:
                self._close_fraction(float(self.config.tp3_qty_pct) / 100.0)
                self._is_take_tp3 = True
            if self._safe_stop_price > 0.0 and high >= self._safe_stop_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_trade_flags()

    def _close_fraction(self, fraction: float) -> None:
        assert self.instrument is not None
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return
        pos = positions[0]
        qty = abs(float(pos.quantity))
        close_qty = qty * fraction
        if close_qty <= 0.0:
            return
        try:
            quantity = self.instrument.make_qty(close_qty, round_down=True)
        except ValueError:
            return
        if quantity.as_double() <= 0.0:
            return
        side = OrderSide.SELL if pos.is_long else OrderSide.BUY
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                reduce_only=True,
            ),
        )

    def _reset_trade_flags(self) -> None:
        self._entry_price = 0.0
        self._safe_stop_price = 0.0
        self._is_take_tp1 = False
        self._is_take_tp2 = False
        self._is_take_tp3 = False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self._entry_price = price
        self._safe_stop_price = 0.0
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )

    def _qty(self, price: float):
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        balance = account.balance_total(self.instrument.settlement_currency) if account else None
        if balance is None:
            return None
        raw = (
            balance.as_double()
            * self.config.notional_fraction
            * self._order_scale
            / (price * float(self.instrument.multiplier))
        )
        try:
            return self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._kf = None
        self._velo = 0.0
        self._regime_long = True
        self._stop_percent = float(self.config.stop_percent_max)
        self._stop_loss_line = 0.0
        self._stopped_out_long = False
        self._stopped_out_short = False
        self._order_scale = 1.0
        self._tp1 = float(self.config.tp1_pct)
        self._tp2 = float(self.config.tp2_pct)
        self._tp3 = float(self.config.tp3_pct)
        self._reset_trade_flags()
        self._last_flip_profitable = True
