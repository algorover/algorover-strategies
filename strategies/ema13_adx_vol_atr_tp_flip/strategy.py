from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema13-adx-vol-atr-tp-flip"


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


class _Dmi:
    def __init__(self, length: int) -> None:
        self._tr = _WilderRma(length)
        self._plus = _WilderRma(length)
        self._minus = _WilderRma(length)
        self._adx = _WilderRma(length)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self.adx = 0.0
        self._initialized = False

    @property
    def initialized(self) -> bool:
        return self._initialized

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_high is None:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return
        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        trur = self._tr.update(tr)
        plus_r = self._plus.update(plus_dm)
        minus_r = self._minus.update(minus_dm)
        self._prev_high, self._prev_low, self._prev_close = high, low, close
        if trur is None or plus_r is None or minus_r is None:
            return
        di_plus = 0.0 if trur == 0.0 else 100.0 * plus_r / trur
        di_minus = 0.0 if trur == 0.0 else 100.0 * minus_r / trur
        denom = di_plus + di_minus
        dx = 0.0 if denom == 0.0 else abs(di_plus - di_minus) / denom * 100.0
        adx_r = self._adx.update(dx)
        if adx_r is None:
            return
        self.adx = adx_r
        self._initialized = True


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, high: float, low: float, close: float) -> None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self.length:
                return
            self.value = sum(self._pending) / self.length
            return
        self.value = ((self.length - 1) * self.value + tr) / self.length


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class Ema13AdxVolAtrTpFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 13
    adx_length: PositiveInt = 14
    adx_threshold: PositiveFloat = 30.0
    atr_length: PositiveInt = 14
    atr_profit_mult: PositiveFloat = 1.5
    volume_ma_length: PositiveInt = 5
    volume_multiplier: PositiveFloat = 1.5
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Ema13AdxVolAtrTpFlip(Strategy):
    """EMA price cross with ADX/volume filters and ATR profit target only.

    FMZ index 5710 (Advanced-EMA-Crossover-Momentum-Trend-Capture-Strategy.md).
    Long on ``crossover(close, ema13)`` with green candle, ADX > 30, volume spike;
    short on bearish cross with red candle and same filters. Exit at entry ± 1.5×ATR;
    the source has no stop-loss. Source ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``.
    Entries only open from flat; an opposite signal while in a position is ignored.

    Changelog 2026-08-21: refresh ATR profit target on repeat same-direction
    signals while already in that leg (Pine ``longProfitTarget``/``shortProfitTarget``).

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; entries require a flat account with no pending orders. The
    added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    2-hour bar breaches the percentage from the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: Ema13AdxVolAtrTpFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._dmi = _Dmi(int(config.adx_length))
        self._atr = _WilderAtr(int(config.atr_length))
        self._vol_sma = SimpleMovingAverage(int(config.volume_ma_length))
        self._prev_close: float | None = None
        self._prev_ema: float | None = None
        self._profit_target = 0.0
        self._exit_pending = False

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
        high = bar.high.as_double()
        low = bar.low.as_double()
        buy_sig, sell_sig = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if is_long and self._profit_target > 0.0 and high >= self._profit_target:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._profit_target = 0.0
            is_long = False
        elif is_short and self._profit_target > 0.0 and low <= self._profit_target:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._profit_target = 0.0
            is_short = False

        if self._has_pending() or (not buy_sig and not sell_sig):
            return
        close = bar.close.as_double()
        atr = float(self._atr.value or 0.0)
        if buy_sig and not is_short:
            self._profit_target = close + atr * float(self.config.atr_profit_mult)
            if is_long:
                return
            self._enter(OrderSide.BUY, close)
        elif sell_sig and not is_long:
            self._profit_target = close - atr * float(self.config.atr_profit_mult)
            if is_short:
                return
            self._enter(OrderSide.SELL, close)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._profit_target = 0.0
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        prev_close = self._prev_close
        prev_ema = self._prev_ema
        self._ema.update_raw(close)
        self._dmi.update(high, low, close)
        self._atr.update(high, low, close)
        self._vol_sma.update_raw(volume)
        ema = float(self._ema.value)
        self._prev_close = close
        self._prev_ema = ema
        if (
            not self._ema.initialized
            or not self._dmi.initialized
            or not self._atr.initialized
            or not self._vol_sma.initialized
            or prev_close is None
            or prev_ema is None
        ):
            return False, False
        if not trade:
            return False, False
        strong = self._dmi.adx > float(self.config.adx_threshold)
        vol_spike = volume > float(self._vol_sma.value) * float(self.config.volume_multiplier)
        buy_cross = crossed_over(prev_close, prev_ema, close, ema)
        sell_cross = crossed_under(prev_close, prev_ema, close, ema)
        buy_sig = buy_cross and close > open_ and strong and vol_spike
        sell_sig = sell_cross and close < open_ and strong and vol_spike
        return buy_sig, sell_sig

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema.reset()
        self._prev_close = None
        self._prev_ema = None
        self._profit_target = 0.0
        self._exit_pending = False
