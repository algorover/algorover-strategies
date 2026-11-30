from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "pivot-supertrend-adx-rsi-long"


class _PivotTracker:
    def __init__(self, left: int, right: int) -> None:
        self._left = left
        self._window = left + right + 1
        self._highs: deque[float] = deque(maxlen=self._window)
        self._lows: deque[float] = deque(maxlen=self._window)

    def update(self, high: float, low: float) -> tuple[float | None, float | None]:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self._window:
            return None, None
        highs = list(self._highs)
        lows = list(self._lows)
        center = self._left
        ph = highs[center] if highs[center] >= max(highs[:center] + highs[center + 1 :]) else None
        pl = lows[center] if lows[center] <= min(lows[:center] + lows[center + 1 :]) else None
        return ph, pl

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()


class _PivotPointSuperTrend:
    def __init__(self, factor: float) -> None:
        self._factor = factor
        self._center: float | None = None
        self._t_up: float | None = None
        self._t_down: float | None = None
        self._trend = 1
        self._prev_close: float | None = None

    def update(
        self,
        close: float,
        pivot_high: float | None,
        pivot_low: float | None,
        atr: float,
    ) -> tuple[float | None, bool, bool]:
        last_pp = pivot_high if pivot_high is not None else pivot_low
        if last_pp is not None:
            if self._center is None:
                self._center = last_pp
            else:
                self._center = (self._center * 2.0 + last_pp) / 3.0
        if self._center is None:
            return None, False, False

        up = self._center - self._factor * atr
        dn = self._center + self._factor * atr
        prev_close = close if self._prev_close is None else self._prev_close
        if self._t_up is None or self._t_down is None:
            self._t_up, self._t_down = up, dn
            self._prev_close = close
            return None, False, False

        prior_t_up, prior_t_down = self._t_up, self._t_down
        self._t_up = max(up, prior_t_up) if prev_close > prior_t_up else up
        self._t_down = min(dn, prior_t_down) if prev_close < prior_t_down else dn
        if close > prior_t_down:
            self._trend = 1
        elif close < prior_t_up:
            self._trend = -1
        trailing = self._t_up if self._trend == 1 else self._t_down
        buy = close > trailing
        sell = close < trailing
        self._prev_close = close
        return trailing, buy, sell

    def reset(self) -> None:
        self._center = self._t_up = self._t_down = self._prev_close = None
        self._trend = 1


class _WilderRsi:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._avg_gain: float | None = None
        self._avg_loss: float | None = None
        self._pending_gains: list[float] = []
        self._pending_losses: list[float] = []

    def update(self, close: float) -> float | None:
        if self._prev_close is None:
            self._prev_close = close
            return None
        change = close - self._prev_close
        self._prev_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._avg_gain is None:
            self._pending_gains.append(gain)
            self._pending_losses.append(loss)
            if len(self._pending_gains) < self._length:
                return None
            self._avg_gain = sum(self._pending_gains) / self._length
            self._avg_loss = sum(self._pending_losses) / self._length
        else:
            assert self._avg_loss is not None
            self._avg_gain = ((self._length - 1) * self._avg_gain + gain) / self._length
            self._avg_loss = ((self._length - 1) * self._avg_loss + loss) / self._length
        if self._avg_loss == 0.0:
            self.value = 100.0
        else:
            rs = self._avg_gain / self._avg_loss
            self.value = 100.0 - 100.0 / (1.0 + rs)
        return self.value

    def reset(self) -> None:
        self.value = None
        self._prev_close = None
        self._avg_gain = None
        self._avg_loss = None
        self._pending_gains.clear()
        self._pending_losses.clear()


class _PineHandRolledAdx:
    def __init__(self, length: int) -> None:
        self._length = length
        self._smoothed_tr = 0.0
        self._smoothed_plus = 0.0
        self._smoothed_minus = 0.0
        self._dx_window: deque[float] = deque(maxlen=length)
        self.adx = 0.0
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self._initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_close is None:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = max(high - self._prev_high, 0.0) if up > down else 0.0
        minus_dm = max(self._prev_low - low, 0.0) if down > up else 0.0
        length = self._length
        self._smoothed_tr = self._smoothed_tr - (self._smoothed_tr / length) + tr
        self._smoothed_plus = self._smoothed_plus - (self._smoothed_plus / length) + plus_dm
        self._smoothed_minus = self._smoothed_minus - (self._smoothed_minus / length) + minus_dm
        if self._smoothed_tr > 0.0:
            di_plus = self._smoothed_plus / self._smoothed_tr * 100.0
            di_minus = self._smoothed_minus / self._smoothed_tr * 100.0
            denom = di_plus + di_minus
            dx = abs(di_plus - di_minus) / denom * 100.0 if denom else 0.0
        else:
            dx = 0.0
        self._dx_window.append(dx)
        if len(self._dx_window) == self._dx_window.maxlen:
            self.adx = sum(self._dx_window) / len(self._dx_window)
            self._initialized = True
        self._prev_high, self._prev_low, self._prev_close = high, low, close

    @property
    def initialized(self) -> bool:
        return self._initialized

    def reset(self) -> None:
        self._smoothed_tr = 0.0
        self._smoothed_plus = 0.0
        self._smoothed_minus = 0.0
        self._dx_window.clear()
        self.adx = 0.0
        self._prev_high = self._prev_low = self._prev_close = None
        self._initialized = False


class PivotSupertrendAdxRsiLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    pivot_period: PositiveInt = 2
    atr_factor: PositiveFloat = 2.0
    atr_period: PositiveInt = 18
    adx_length: PositiveInt = 14
    adx_threshold: PositiveFloat = 14.0
    ma_length: PositiveInt = 21
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 65.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.39


class PivotSupertrendAdxRsiLong(Strategy):
    """Pivot SuperTrend long with ADX, SMA21, and RSI overbought entry filter.

    FMZ index 5452 (Trend-Tracking-Trailing-Stop-Strategy.md). Pine long when
    ``close > Trailingsl`` and ``sma(21) < close`` and ``ADX > 14`` and ``rsi > 65``;
    close long when ``close < Trailingsl``. Pivot SuperTrend uses PP period 2, ATR factor 2,
    ATR period 18. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. Pine date window inputs
    omitted (always-on in port).

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). The source has no loss exit, so ``stop_loss_pct``
    closes when a completed bar breaches that distance below the actual average entry (also
    after a restart); a net position without a strategy position record, or an unexpected
    short, is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: PivotSupertrendAdxRsiLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        period = int(config.pivot_period)
        self._pivots = _PivotTracker(period, period)
        self._atr = AverageTrueRange(int(config.atr_period), ma_type=MovingAverageType.WILDER)
        self._stpp = _PivotPointSuperTrend(float(config.atr_factor))
        self._adx = _PineHandRolledAdx(int(config.adx_length))
        self._ma = SimpleMovingAverage(int(config.ma_length))
        self._rsi = _WilderRsi(int(config.rsi_length))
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
        signals = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        risk_hit = is_short or (is_long and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        ))
        if self._exit_pending or risk_hit:
            if self._latch_exit(is_long or is_short):
                return
            is_long = False
        if signals is None or self._has_pending():
            return

        close = bar.close.as_double()

        if is_long and signals["sell"]:
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if signals["buy"] and not is_long:
            self._enter(close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        ph, pl = self._pivots.update(high, low)
        self._atr.update_raw(high, low, close)
        self._adx.update(high, low, close)
        self._ma.update_raw(close)
        rsi_val = self._rsi.update(close)

        if not (self._atr.initialized and self._adx.initialized and self._ma.initialized and rsi_val is not None):
            if self._atr.initialized:
                self._stpp.update(close, ph, pl, float(self._atr.value))
            return None

        _, st_buy, st_sell = self._stpp.update(close, ph, pl, float(self._atr.value))
        ma_val = float(self._ma.value)
        buy = (
            st_buy
            and ma_val < close
            and self._adx.adx > float(self.config.adx_threshold)
            and rsi_val > float(self.config.rsi_overbought)
        )
        sell = st_sell

        if not trade:
            return None
        return {"buy": buy, "sell": sell}

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        return True

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self._pivots.reset()
        self._atr.reset()
        self._stpp.reset()
        self._adx.reset()
        self._ma.reset()
        self._rsi.reset()
        self._exit_pending = False
