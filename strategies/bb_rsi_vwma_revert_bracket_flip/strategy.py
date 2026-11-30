from __future__ import annotations

from collections import deque
from datetime import timedelta
from statistics import mean, pstdev

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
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
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class BbRsiVwmaRevertBracketFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.5
    rsi_length: PositiveInt = 5
    rsi_overbought: PositiveFloat = 75.0
    rsi_oversold: PositiveFloat = 25.0
    vwma_length: PositiveInt = 50
    atr_length: PositiveInt = 14
    vol_stdev_length: PositiveInt = 14
    vol_sma_length: PositiveInt = 20
    use_adaptive_sl: bool = True
    sl_multiplier_high: PositiveFloat = 2.0
    sl_multiplier_low: PositiveFloat = 1.5
    sl_multiplier_fixed: PositiveFloat = 1.8
    stop_loss_pct: PositiveFloat = 0.01
    take_profit_pct: PositiveFloat = 0.02
    max_stop_ticks: PositiveInt = 20
    aggressive_sl_mult: PositiveFloat = 1.2
    aggressive_tp_mult: PositiveFloat = 0.8
    warmup_days: PositiveInt = 90


class BbRsiVwmaRevertBracketFlip(Strategy):
    """BB RSI VWMA mean reversion with strict/aggressive brackets.

    FMZ index 5761 (高频均值回归策略利用固定止损和获利目标的波动区间交易系统-
    High-Frequency-Mean-Reversion-Trading-System-with-Fixed-Stop-Loss-and-Take-Profit-
    for-Volatility-Zone-Trading.md). Strict long on RSI oversold + lower BB with price
    above VWMA; strict short on RSI overbought + upper BB below VWMA; aggressive mid-band
    variants when flat. ATR adaptive stop capped at 20 ticks; 1%/2% bracket distances.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    2026-08-21 review: strict entries skip when already same-direction (Pine pyramiding=0).
    """

    def __init__(self, config: BbRsiVwmaRevertBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.bb_length)
        vwma_len = int(config.vwma_length)
        self._closes: deque[float] = deque(maxlen=length)
        self._close_vwma: deque[float] = deque(maxlen=vwma_len)
        self._volumes_vwma: deque[float] = deque(maxlen=vwma_len)
        self._vol_stdev_window: deque[float] = deque(maxlen=int(config.vol_stdev_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._vol_sma = SimpleMovingAverage(int(config.vol_sma_length))
        self._stop_price = 0.0
        self._target_price = 0.0
        self._pending_final_stop = 0.0
        self._pending_fixed_tp = 0.0
        self._pending_aggressive = False
        self._pending_strict_long = False
        self._pending_strict_short = False
        self._pending_aggr_long = False
        self._pending_aggr_short = False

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
        long_sig, short_sig = self._advance(bar, trade=True)
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long and (low <= self._stop_price or high >= self._target_price):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_brackets()
            is_long = False
        elif is_short and (high >= self._stop_price or low <= self._target_price):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_brackets()
            is_short = False

        if self._has_pending():
            return

        flat = not is_long and not is_short
        if long_sig and self._pending_strict_long and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()
            self._set_brackets(
                close,
                self._pending_final_stop,
                self._pending_fixed_tp,
                long=True,
                aggressive=False,
            )
            self._enter(OrderSide.BUY, close)
        elif short_sig and self._pending_strict_short and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()
            self._set_brackets(
                close,
                self._pending_final_stop,
                self._pending_fixed_tp,
                long=False,
                aggressive=False,
            )
            self._enter(OrderSide.SELL, close)
        elif flat and long_sig and self._pending_aggr_long:
            self._set_brackets(
                close,
                self._pending_final_stop,
                self._pending_fixed_tp,
                long=True,
                aggressive=True,
            )
            self._enter(OrderSide.BUY, close)
        elif flat and short_sig and self._pending_aggr_short:
            self._set_brackets(
                close,
                self._pending_final_stop,
                self._pending_fixed_tp,
                long=False,
                aggressive=True,
            )
            self._enter(OrderSide.SELL, close)

    def _bands(self) -> tuple[float, float, float, float, float] | None:
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)
        basis = mean(window)
        dev = float(self.config.bb_mult) * pstdev(window)
        upper = basis + dev
        lower = basis - dev
        mid_upper = basis + (upper - basis) * 0.5
        mid_lower = basis - (basis - lower) * 0.5
        return basis, upper, lower, mid_upper, mid_lower

    def _vwma(self) -> float | None:
        if len(self._close_vwma) < int(self.config.vwma_length):
            return None
        closes = list(self._close_vwma)
        vols = list(self._volumes_vwma)
        vol_sum = sum(vols)
        if vol_sum <= 0.0:
            return None
        return sum(c * v for c, v in zip(closes, vols, strict=True)) / vol_sum

    def _final_stop(self, close: float) -> float | None:
        if not self._atr.initialized or len(self._vol_stdev_window) < int(self.config.vol_stdev_length):
            return None
        if not self._vol_sma.initialized:
            return None
        volatility = pstdev(list(self._vol_stdev_window))
        if self.config.use_adaptive_sl:
            sl_mult = (
                float(self.config.sl_multiplier_high)
                if volatility > float(self._vol_sma.value)
                else float(self.config.sl_multiplier_low)
            )
        else:
            sl_mult = float(self.config.sl_multiplier_fixed)
        stop_loss = float(self._atr.value) * sl_mult
        if self.instrument is None:
            return stop_loss
        max_stop = float(self.config.max_stop_ticks) * float(self.instrument.price_increment)
        return min(stop_loss, max_stop)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        self._closes.append(close)
        self._close_vwma.append(close)
        self._volumes_vwma.append(volume)
        self._vol_stdev_window.append(close)
        self._rsi.update_raw(close)
        self._atr.handle_bar(bar)
        if self._atr.initialized:
            vol = pstdev(list(self._vol_stdev_window)) if len(self._vol_stdev_window) >= 2 else 0.0
            self._vol_sma.update_raw(vol)

        long_sig = short_sig = False
        self._pending_strict_long = False
        self._pending_strict_short = False
        self._pending_aggr_long = False
        self._pending_aggr_short = False
        self._pending_aggressive = False

        bands = self._bands()
        vwma = self._vwma()
        final_stop = self._final_stop(close)
        if (
            trade
            and bands is not None
            and vwma is not None
            and final_stop is not None
            and self._rsi.initialized
        ):
            _, upper, lower, mid_upper, mid_lower = bands
            rsi_pct = float(self._rsi.value) * 100.0
            ob = float(self.config.rsi_overbought)
            os = float(self.config.rsi_oversold)
            long_strict = rsi_pct <= os and close <= lower and close > vwma
            short_strict = rsi_pct >= ob and close >= upper and close < vwma
            long_aggressive = rsi_pct <= os + 5.0 and close <= mid_lower and close > vwma
            short_aggressive = rsi_pct >= ob - 5.0 and close >= mid_upper and close < vwma
            self._pending_final_stop = final_stop
            self._pending_fixed_tp = close * float(self.config.take_profit_pct)
            self._pending_strict_long = long_strict
            self._pending_strict_short = short_strict
            self._pending_aggr_long = long_aggressive
            self._pending_aggr_short = short_aggressive
            long_sig = long_strict or long_aggressive
            short_sig = short_strict or short_aggressive
            self._pending_aggressive = (long_aggressive or short_aggressive) and not (
                long_strict or short_strict
            )
        return long_sig, short_sig

    def _set_brackets(
        self,
        entry: float,
        final_stop: float,
        fixed_tp: float,
        *,
        long: bool,
        aggressive: bool,
    ) -> None:
        sl_dist = final_stop * (float(self.config.aggressive_sl_mult) if aggressive else 1.0)
        tp_dist = fixed_tp * (float(self.config.aggressive_tp_mult) if aggressive else 1.0)
        if long:
            self._stop_price = entry - sl_dist
            self._target_price = entry + tp_dist
        else:
            self._stop_price = entry + sl_dist
            self._target_price = entry - tp_dist

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._target_price = 0.0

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
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bb-rsi-vwma-revert-bracket-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-rsi-vwma-revert-bracket-flip",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._close_vwma.clear()
        self._volumes_vwma.clear()
        self._vol_stdev_window.clear()
        self._rsi.reset()
        self._atr.reset()
        self._vol_sma.reset()
        self._clear_brackets()
