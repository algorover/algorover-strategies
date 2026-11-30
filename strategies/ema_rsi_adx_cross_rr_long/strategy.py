from __future__ import annotations

from datetime import timedelta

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

STRATEGY_SLUG = "ema-rsi-adx-cross-rr-long"


class _WilderRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._pending: list[float] = []

    def update(self, src: float) -> float | None:
        if self.value is None:
            self._pending.append(src)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            return self.value
        self.value = ((self.length - 1) * self.value + src) / self.length
        return self.value

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def reset(self) -> None:
        self.value = None
        self._pending.clear()


class _DmiAdx:
    """Pine ta.dmi with adxSmoothing=1 maps to single-pass DX RMA."""

    def __init__(self, length: int) -> None:
        self._tr = _WilderRma(length)
        self._plus = _WilderRma(length)
        self._minus = _WilderRma(length)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self.adx = 0.0
        self._initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_high is None:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return
        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        tr_r = self._tr.update(tr)
        plus_r = self._plus.update(plus_dm)
        minus_r = self._minus.update(minus_dm)
        self._prev_high, self._prev_low, self._prev_close = high, low, close
        if tr_r is None or plus_r is None or minus_r is None:
            return
        plus_di = 0.0 if tr_r == 0.0 else 100.0 * plus_r / tr_r
        minus_di = 0.0 if minus_r == 0.0 else 100.0 * minus_r / tr_r
        denom = plus_di + minus_di
        dx = 0.0 if denom == 0.0 else 100.0 * abs(plus_di - minus_di) / denom
        self.adx = dx
        self._initialized = True

    @property
    def initialized(self) -> bool:
        return self._initialized

    def reset(self) -> None:
        self._tr.reset()
        self._plus.reset()
        self._minus.reset()
        self._prev_high = self._prev_low = self._prev_close = None
        self.adx = 0.0
        self._initialized = False


class EmaRsiAdxCrossRrLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_length: PositiveInt = 9
    slow_ema_length: PositiveInt = 21
    rsi_period: PositiveInt = 14
    adx_period: PositiveInt = 14
    adx_threshold: PositiveFloat = 20.0
    rsi_buy_max: PositiveFloat = 60.0
    rsi_sell_min: PositiveFloat = 40.0
    warmup_days: PositiveInt = 90
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.42


class EmaRsiAdxCrossRrLong(Strategy):
    """EMA crossover long with RSI and ADX filters.

    FMZ index 4230 (Multi-Technical-Indicator-Crossover-Momentum-Quantitative-Trading-Strategy-Integration-Analysis-Based-on-EMA-RSI-and-ADX.md).
    Long on fast EMA cross above slow when RSI<60 and ADX>20; exit long on crossunder
    when RSI>40 and ADX>20. Pine ``strategy.exit`` RR bracket degenerates at entry
    (zero risk distance) — port uses signal exit only.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Managed runtime contract: one long position. Openings are sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. The added
    ``stop_loss_pct`` loss exit (not in the source) is checked on completed bars from
    the actual average entry price, so it also protects a position found after a
    restart; a hit cancels open orders and latches reduce-only closes until actually
    flat with no pending orders. An open position without a position record is closed.
    """

    def __init__(self, config: EmaRsiAdxCrossRrLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = ExponentialMovingAverage(int(config.fast_ema_length))
        self._slow = ExponentialMovingAverage(int(config.slow_ema_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_period), ma_type=MovingAverageType.WILDER)
        self._dmi = _DmiAdx(int(config.adx_period))
        self._prev_fast = 0.0
        self._prev_slow = 0.0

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
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        if self._exit_pending or (in_position and self._stop_hit(bar.low.as_double())):
            if self._latch_exit(in_position):
                return
            is_long = False
        if signals is None or self._has_pending():
            return
        buy_sig, sell_sig = signals
        close = bar.close.as_double()
        if buy_sig and not is_long:
            self._enter(OrderSide.BUY, close)
        elif sell_sig and is_long:
            self.close_all_positions(trade_id, reduce_only=True)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        self._rsi.update_raw(close)
        self._dmi.update(high, low, close)
        if not (
            self._fast.initialized
            and self._slow.initialized
            and self._rsi.initialized
            and self._dmi.initialized
        ):
            return None
        fast = float(self._fast.value)
        slow = float(self._slow.value)
        rsi = float(self._rsi.value)
        adx = self._dmi.adx
        crossed_over = self._prev_fast <= self._prev_slow and fast > slow
        crossed_under = self._prev_fast >= self._prev_slow and fast < slow
        buy_sig = crossed_over and rsi < float(self.config.rsi_buy_max) and adx > float(
            self.config.adx_threshold
        )
        sell_sig = crossed_under and rsi > float(self.config.rsi_sell_min) and adx > float(
            self.config.adx_threshold
        )
        self._prev_fast = fast
        self._prev_slow = slow
        if not trade:
            return None
        return buy_sig, sell_sig

    def _stop_hit(self, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or not positions[0].is_long:
            # No long position record (or an unexpected short): exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        # Scaled by 100 so an exact boundary touch is not lost to float rounding.
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def on_position_closed(self, event) -> None:
        if self._exit_pending and not self._has_pending() and not self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        ):
            self._exit_pending = False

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._fast.reset()
        self._slow.reset()
        self._rsi.reset()
        self._dmi.reset()
        self._prev_fast = 0.0
        self._prev_slow = 0.0
