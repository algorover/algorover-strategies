from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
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
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "stoch-rsi-volume"


class StochRsiVolumeConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """StochRSI K/D polarity flip filtered by volume and candle color."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 14
    stoch_period: PositiveInt = 14
    smooth_k: PositiveInt = 3
    smooth_d: PositiveInt = 3
    volume_ma_period: PositiveInt = 7
    stop_loss_pct: PositiveFloat = 2.0
    take_profit_pct: PositiveFloat = 4.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class StochRsiVolume(Strategy):
    """Port of FMZ StochRSI + volume long/short strategy.

    Level flips from negative to non-negative with a green bar and above-average
    volume for longs; the opposite for shorts. Percent SL/TP added for risk
    control because the source only used reverse entries.

    2026-08-11: fixed a ``prev_level``/``level`` bookkeeping bug where
    ``on_bar`` read ``self._prev_level`` before calling ``_update``,
    comparing the current bar's level against the level from two bars back
    instead of one (some single-bar flip-and-reflip sequences were missed
    entirely). Also fixed the RSI ``ma_type`` default (EMA instead of Pine's
    Wilder-smoothed ``rsi()``).

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and exposure gate; the percent
    stop is checked from the actual average entry on the completed-bar close with an exit
    latch that cancels open orders and closes reduce-only until flat; exits use the actual position.
    """

    def __init__(self, config: StochRsiVolumeConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_bar_type = config.bar_type
        self.rsi = RelativeStrengthIndex(config.rsi_period, ma_type=MovingAverageType.WILDER)
        self.volume_ma = SimpleMovingAverage(config.volume_ma_period)
        hist = config.stoch_period + config.smooth_k + config.smooth_d + 5
        self._rsi_hist: deque[float] = deque(maxlen=hist)
        self._k_series: deque[float] = deque(maxlen=config.smooth_d + 2)

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._signals(bar)
        if self._risk_exit(bar):
            return
        if signals is None or self._has_pending():
            return
        buy, sell = signals
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long or is_short:
            entry = self._average_entry()
            if entry is None:
                return
            tp = float(self.config.take_profit_pct) / 100.0
            if is_long:
                hit = close >= entry * (1.0 + tp) or sell
            else:
                hit = close <= entry * (1.0 - tp) or buy
            if hit:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self.config.allow_long and buy:
            self._enter(OrderSide.BUY, close)
        elif self.config.allow_short and sell:
            self._enter(OrderSide.SELL, close)

    def _signals(self, bar: Bar) -> tuple[bool, bool] | None:
        prev_level = self._level()
        self._update(bar)
        level = self._level()
        if level is None or prev_level is None or not self.volume_ma.initialized:
            return None
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        vol = bar.volume.as_double()
        vol_ok = vol > self.volume_ma.value
        buy = prev_level <= -1 and level > -1 and close > open_ and vol_ok
        sell = prev_level >= 1 and level < 1 and close < open_ and vol_ok
        return buy, sell

    def _update(self, bar: Bar) -> None:
        close = bar.close.as_double()
        vol = bar.volume.as_double()
        self.rsi.update_raw(close)
        self.volume_ma.update_raw(max(vol, 0.0))
        if self.rsi.initialized:
            self._rsi_hist.append(self.rsi.value)
            k = self._smoothed_k()
            if k is not None:
                self._k_series.append(k)

    def _smoothed_k(self) -> float | None:
        period = self.config.stoch_period
        if len(self._rsi_hist) < period:
            return None
        window = list(self._rsi_hist)[-period:]
        lo, hi = min(window), max(window)
        raw = 50.0 if hi <= lo else 100.0 * (window[-1] - lo) / (hi - lo)
        # Keep a short buffer of raw K for SMA(smooth_k)
        if not hasattr(self, "_raw_k"):
            self._raw_k: deque[float] = deque(maxlen=self.config.smooth_k)
        self._raw_k.append(raw)
        if len(self._raw_k) < self.config.smooth_k:
            return None
        vals = list(self._raw_k)
        return sum(vals) / len(vals)

    def _level(self) -> int | None:
        if len(self._k_series) < self.config.smooth_d:
            return None
        k_vals = list(self._k_series)
        k = k_vals[-1]
        d = sum(k_vals[-self.config.smooth_d :]) / self.config.smooth_d
        return 1 if (k - d) >= 0 else -1

    def _is_in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )

    def _risk_exit(self, bar: Bar) -> bool:
        """Run the percent stop and exit latch; True while the exit is still in progress."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(bar.close.as_double(), bar.close.as_double(), is_long=is_long)
        if self._exit_pending or stop_hit:
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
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

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, checked on a completed bar."""
        entry = self._average_entry()
        if entry is None or entry <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self.rsi.reset()
        self.volume_ma.reset()
        self._rsi_hist.clear()
        self._k_series.clear()
        if hasattr(self, "_raw_k"):
            self._raw_k.clear()
