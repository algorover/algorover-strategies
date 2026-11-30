from __future__ import annotations

from datetime import datetime, timedelta, timezone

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
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema-adx-rsi-vwap-atr-bracket-flip"


class _WilderRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value = 0.0
        self._pending: list[float] = []
        self._ready = False

    def update(self, src: float) -> float | None:
        if not self._ready:
            self._pending.append(src)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            self._ready = True
            return self.value
        self.value = ((self.length - 1) * self.value + src) / self.length
        return self.value


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            return self.value
        self.value = ((self._length - 1) * self.value + tr) / self._length
        return self.value


class _PineAdx:
    """Replicate Pine manual ADX using RMA of DM over RMA(high-low)."""

    def __init__(self, length: int) -> None:
        self._length = length
        self._plus_rma = _WilderRma(length)
        self._minus_rma = _WilderRma(length)
        self._range_rma = _WilderRma(length)
        self._adx_rma = _WilderRma(length)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self.adx: float | None = None

    def update(self, high: float, low: float) -> float | None:
        if self._prev_high is None:
            self._prev_high, self._prev_low = high, low
            return None
        up_move = high - self._prev_high
        down_move = self._prev_low - low
        plus_dm = up_move if up_move > down_move and up_move > 0.0 else 0.0
        minus_dm = down_move if down_move > up_move and down_move > 0.0 else 0.0
        range_val = high - low
        self._prev_high, self._prev_low = high, low
        plus_r = self._plus_rma.update(plus_dm)
        minus_r = self._minus_rma.update(minus_dm)
        range_r = self._range_rma.update(range_val)
        if plus_r is None or minus_r is None or range_r is None or range_r == 0.0:
            return None
        plus_di = 100.0 * plus_r / range_r
        minus_di = 100.0 * minus_r / range_r
        denom = plus_di + minus_di
        dx = 0.0 if denom == 0.0 else 100.0 * abs(plus_di - minus_di) / denom
        adx_r = self._adx_rma.update(dx)
        if adx_r is None:
            return None
        self.adx = adx_r
        return self.adx


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class EmaAdxRsiVwapAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_short_length: PositiveInt = 20
    ema_long_length: PositiveInt = 50
    adx_length: PositiveInt = 14
    adx_min: PositiveFloat = 15.0
    rsi_length: PositiveInt = 14
    rsi_long_min: PositiveFloat = 45.0
    rsi_short_max: PositiveFloat = 55.0
    atr_multiplier: PositiveFloat = 1.5
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class EmaAdxRsiVwapAtrBracketFlip(Strategy):
    """EMA cross with ADX, RSI, VWAP confirmation and ATR stop bracket flip.

    FMZ index 3976 (Multi-Indicator-Fusion-Options-Selling-Strategy-Trend-Confirmation-with-ATR-Dynamic-Stop-Loss-Optimization.md).
    Options spread narrative mapped to futures long/short: long on EMA cross up with ADX>15,
    RSI>45, close>VWAP; short mirror with RSI<55. Stop at entry ± ATR×1.5. Source ``period: 1h``.

    Managed runtime contract: one netting position. Openings are sized by the
    shared capital-fraction decision against the Runtime exposure snapshot. A
    reversal closes reduce-only first and opens the new side (arming its ATR
    stop) only once the strategy is flat with no working orders. The existing
    ATR stop fixed at entry is kept as the loss exit; a stop hit cancels orders
    and latches reduce-only closes until actually flat, with no entry on that
    path.
    """

    def __init__(self, config: EmaAdxRsiVwapAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.ema_short_length >= config.ema_long_length:
            raise ValueError("ema_short_length must be less than ema_long_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_short = ExponentialMovingAverage(int(config.ema_short_length))
        self._ema_long = ExponentialMovingAverage(int(config.ema_long_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._adx = _PineAdx(int(config.adx_length))
        self._atr = _WilderAtr(int(config.adx_length))
        self._prev_short: float | None = None
        self._prev_long: float | None = None
        self._session_date = None
        self._session_pv = 0.0
        self._session_volume = 0.0
        self._stop_price = 0.0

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
        signals = self._advance(bar, trade=True)
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if self._exit_pending or ((is_long or is_short) and self._stop_price <= 0.0):
            # Restart without recorded stop state: fail closed.
            self._run_exit_latch(is_long, is_short)
            return
        if signals is None:
            return
        long_sig, short_sig = signals
        low = bar.low.as_double()
        high = bar.high.as_double()
        if self._stop_price > 0.0 and (
            (is_long and low <= self._stop_price) or (is_short and high >= self._stop_price)
        ):
            self._stop_price = 0.0
            self._run_exit_latch(is_long, is_short)
            return
        if self._has_pending():
            return
        close = bar.close.as_double()
        atr_val = self._atr.value
        if long_sig and not is_long and atr_val is not None:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif short_sig and not is_short and atr_val is not None:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        session_date = datetime.fromtimestamp(
            bar.ts_event / 1_000_000_000,
            timezone.utc,
        ).date()
        if session_date != self._session_date:
            self._session_date = session_date
            self._session_pv = 0.0
            self._session_volume = 0.0
        self._session_pv += close * volume
        self._session_volume += volume
        vwap = self._session_pv / self._session_volume if self._session_volume > 0.0 else close

        prev_short = self._prev_short
        prev_long = self._prev_long
        self._ema_short.update_raw(close)
        self._ema_long.update_raw(close)
        self._rsi.update_raw(close)
        self._adx.update(high, low)
        self._atr.update(high, low, close)
        if not (
            self._ema_short.initialized
            and self._ema_long.initialized
            and self._rsi.initialized
            and self._adx.adx is not None
            and self._atr.value is not None
            and prev_short is not None
            and prev_long is not None
        ):
            if self._ema_short.initialized and self._ema_long.initialized:
                self._prev_short = float(self._ema_short.value)
                self._prev_long = float(self._ema_long.value)
            return None
        short_val = float(self._ema_short.value)
        long_val = float(self._ema_long.value)
        rsi_val = float(self._rsi.value) * 100.0
        adx_val = self._adx.adx
        long_sig = (
            crossed_over(prev_short, prev_long, short_val, long_val)
            and adx_val > float(self.config.adx_min)
            and rsi_val > float(self.config.rsi_long_min)
            and close > vwap
        )
        short_sig = (
            crossed_under(prev_short, prev_long, short_val, long_val)
            and adx_val > float(self.config.adx_min)
            and rsi_val < float(self.config.rsi_short_max)
            and close < vwap
        )
        self._prev_short, self._prev_long = short_val, long_val
        if not trade:
            return long_sig, short_sig
        return long_sig, short_sig

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)) + list(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _has_pending(self) -> bool:
        return bool(self._open_orders())

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_reversal = None
        self._enter(*pending)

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
            offset = float(self.config.atr_multiplier) * float(self._atr.value or 0.0)
            self._stop_price = price - offset if side == OrderSide.BUY else price + offset

    def _qty(self, price: float) -> Quantity | None:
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
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
