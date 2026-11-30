from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-laguerre-adx-momentum-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _laguerre_rsi_step(
    close: float,
    gamma: float,
    l0: float,
    l1: float,
    l2: float,
    l3: float,
) -> tuple[float, float, float, float, float]:
    new_l0 = (1.0 - gamma) * close + gamma * l0
    new_l1 = -gamma * new_l0 + l0 + gamma * l1
    new_l2 = -gamma * new_l1 + l1 + gamma * l2
    new_l3 = -gamma * new_l2 + l2 + gamma * l3
    cu = (
        (new_l0 - new_l1 if new_l0 > new_l1 else 0.0)
        + (new_l1 - new_l2 if new_l1 > new_l2 else 0.0)
        + (new_l2 - new_l3 if new_l2 > new_l3 else 0.0)
    )
    cd = (
        (new_l1 - new_l0 if new_l0 < new_l1 else 0.0)
        + (new_l2 - new_l1 if new_l1 < new_l2 else 0.0)
        + (new_l3 - new_l2 if new_l2 < new_l3 else 0.0)
    )
    temp = cu + cd
    larsi = 0.0 if temp == 0.0 else (cu / temp) * 100.0
    return new_l0, new_l1, new_l2, new_l3, larsi


class _WilderRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value = 0.0
        self._pending: list[float] = []
        self._ready = False

    def update(self, value: float) -> float | None:
        if not self._ready:
            self._pending.append(value)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            self._ready = True
            return self.value
        self.value = ((self.length - 1) * self.value + value) / self.length
        return self.value

    def reset(self) -> None:
        self.value = 0.0
        self._pending.clear()
        self._ready = False


class _DmiAdx:
    def __init__(self, di_length: int, adx_smoothing: int) -> None:
        self._tr = _WilderRma(di_length)
        self._plus = _WilderRma(di_length)
        self._minus = _WilderRma(di_length)
        self._adx = _WilderRma(adx_smoothing)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self.adx = 0.0
        self.initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_high is None:
            self._prev_high = high
            self._prev_low = low
            self._prev_close = close
            return
        assert self._prev_low is not None and self._prev_close is not None
        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        tr_r = self._tr.update(tr)
        plus_r = self._plus.update(plus_dm)
        minus_r = self._minus.update(minus_dm)
        self._prev_high = high
        self._prev_low = low
        self._prev_close = close
        if tr_r is None or plus_r is None or minus_r is None or tr_r == 0.0:
            return
        plus_di = 100.0 * plus_r / tr_r
        minus_di = 100.0 * minus_r / tr_r
        denom = plus_di + minus_di
        dx = 0.0 if denom == 0.0 else 100.0 * abs(plus_di - minus_di) / denom
        adx = self._adx.update(dx)
        if adx is not None:
            self.adx = adx
            self.initialized = True

    def reset(self) -> None:
        self._tr.reset()
        self._plus.reset()
        self._minus.reset()
        self._adx.reset()
        self._prev_high = None
        self._prev_low = None
        self._prev_close = None
        self.adx = 0.0
        self.initialized = False


class EmaLaguerreAdxMomentumFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_length: PositiveInt = 16
    slow_ema_length: PositiveInt = 48
    trend_sma_length: PositiveInt = 200
    laguerre_alpha: PositiveFloat = 0.2
    adx_di_length: PositiveInt = 14
    adx_smoothing: PositiveInt = 14
    adx_threshold: PositiveFloat = 20.0
    larsi_bull: PositiveFloat = 80.0
    larsi_bear: PositiveFloat = 20.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class EmaLaguerreAdxMomentumFlip(Strategy):
    """EMA ribbon + Laguerre RSI + ADX momentum breakout flip.

    FMZ index 5163 (Momentum-Breakout-Strategy.md). Long when ``ema16>ema48>sma200``,
    Laguerre RSI>80, ADX>20; short on bear stack with LaRSI<20. Exit on fast/slow
    EMA cross (``use_SLPT=false``). Session/backtest window filters omitted.
    Source ``period: 1m`` → ``1-MINUTE-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite entry closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. ``stop_loss_pct`` is a completed-bar loss exit from the actual
    average entry price (rebuilt from the cache after a restart); a stop hit cancels open
    orders and latches reduce-only closing until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct from the actual fill and exit latch.
    """

    def __init__(self, config: EmaLaguerreAdxMomentumFlipConfig) -> None:
        super().__init__(config)
        if config.fast_ema_length >= config.slow_ema_length:
            raise ValueError("fast_ema_length must be less than slow_ema_length")
        if config.laguerre_alpha >= 1.0:
            raise ValueError("laguerre_alpha must be below 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.fast_ema_length))
        self._ema_slow = ExponentialMovingAverage(int(config.slow_ema_length))
        self._sma_trend = SimpleMovingAverage(int(config.trend_sma_length))
        self._dmi = _DmiAdx(int(config.adx_di_length), int(config.adx_smoothing))
        self._gamma = 1.0 - float(config.laguerre_alpha)
        self._l0 = self._l1 = self._l2 = self._l3 = 0.0
        self._prev_ema_fast: float | None = None
        self._prev_ema_slow: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return
        enter_long, enter_short, exit_long, exit_short = signals
        close = bar.close.as_double()
        side: OrderSide | None = None
        if enter_long and not is_long:
            side = OrderSide.BUY
        elif enter_short and not is_short:
            side = OrderSide.SELL
        closing = (
            (exit_long and is_long)
            or (exit_short and is_short)
            or (side == OrderSide.BUY and is_short)
            or (side == OrderSide.SELL and is_long)
        )
        if closing:
            # Close first; any new side opens only once actually flat.
            self._deferred_entry = (side, close) if side is not None else None
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if side is not None:
            self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        self._sma_trend.update_raw(close)
        self._dmi.update(high, low, close)
        self._l0, self._l1, self._l2, self._l3, larsi = _laguerre_rsi_step(
            close,
            self._gamma,
            self._l0,
            self._l1,
            self._l2,
            self._l3,
        )
        if not (
            self._ema_fast.initialized
            and self._ema_slow.initialized
            and self._sma_trend.initialized
            and self._dmi.initialized
        ):
            return None

        ema_fast = float(self._ema_fast.value)
        ema_slow = float(self._ema_slow.value)
        sma_trend = float(self._sma_trend.value)
        ma_bull = ema_fast > ema_slow and ema_slow > sma_trend
        ma_bear = ema_fast < ema_slow and ema_slow < sma_trend
        active_adx = self._dmi.adx > float(self.config.adx_threshold)
        enter_long = ma_bull and larsi > float(self.config.larsi_bull) and active_adx
        enter_short = ma_bear and larsi < float(self.config.larsi_bear) and active_adx

        exit_long = exit_short = False
        if trade and self._prev_ema_fast is not None and self._prev_ema_slow is not None:
            exit_long = _crossed_under(self._prev_ema_fast, self._prev_ema_slow, ema_fast, ema_slow)
            exit_short = _crossed_over(self._prev_ema_fast, self._prev_ema_slow, ema_fast, ema_slow)

        self._prev_ema_fast = ema_fast
        self._prev_ema_slow = ema_slow
        if not trade:
            return None
        return enter_long, enter_short, exit_long, exit_short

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

    def on_reset(self) -> None:
        self._ema_fast.reset()
        self._ema_slow.reset()
        self._sma_trend.reset()
        self._dmi.reset()
        self._l0 = self._l1 = self._l2 = self._l3 = 0.0
        self._prev_ema_fast = None
        self._prev_ema_slow = None
        self._exit_pending = False
        self._deferred_entry = None
