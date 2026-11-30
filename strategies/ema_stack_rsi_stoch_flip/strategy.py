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
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-stack-rsi-stoch-flip"


class _StochK:
    def __init__(self, period: int) -> None:
        self._period = period
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)
        self.value = 0.0
        self._initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self._period:
            return
        hh = max(self._highs)
        ll = min(self._lows)
        self.value = 0.0 if hh == ll else 100.0 * (close - ll) / (hh - ll)
        self._initialized = True

    @property
    def initialized(self) -> bool:
        return self._initialized

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self.value = 0.0
        self._initialized = False


class EmaStackRsiStochFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema1: PositiveInt = 16
    ema2: PositiveInt = 26
    ema3: PositiveInt = 42
    ema4: PositiveInt = 68
    ema5: PositiveInt = 110
    rsi_period: PositiveInt = 28
    rsi_long_low: PositiveFloat = 40.0
    rsi_long_high: PositiveFloat = 70.0
    rsi_short_low: PositiveFloat = 30.0
    rsi_short_high: PositiveFloat = 60.0
    stoch_period: PositiveInt = 28
    stoch_long_max: PositiveFloat = 80.0
    stoch_short_min: PositiveFloat = 20.0
    stoch_long_exit: PositiveFloat = 95.0
    stoch_short_exit: PositiveFloat = 5.0
    warmup_days: PositiveInt = 120
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaStackRsiStochFlip(Strategy):
    """Five-EMA stack with RSI and Stochastic entry/exit filters.

    FMZ index 3841 (多因子量化交易策略Multi-factor-Quantitative-Trading-Strategy.md).
    Long when EMA8>13>21>34>55, RSI 40-70, and Stoch K<80; short mirrored.
    Exit when EMA13 crosses EMA55 wrong way, RSI extreme, or Stoch K extreme.
    Source ``period: 2d`` → ``1-DAY-LAST-EXTERNAL`` (Binance no 2d); lengths
    scaled ×2 (8/13/21/34/55 → 16/26/42/68/110, RSI/Stoch 14→28).

    Single position, long or short; entries only while flat. Opening orders go only
    through the shared managed capital-fraction decision with the Runtime exposure
    snapshot. The added ``stop_loss_pct`` loss exit (not in the source) closes
    reduce-only when a completed bar breaches the percentage from the actual average
    entry price, then latches (cancel open orders, keep closing) until flat. A net
    position without a strategy position record (e.g. after a restart) is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: EmaStackRsiStochFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._emas = [
            ExponentialMovingAverage(int(config.ema1)),
            ExponentialMovingAverage(int(config.ema2)),
            ExponentialMovingAverage(int(config.ema3)),
            ExponentialMovingAverage(int(config.ema4)),
            ExponentialMovingAverage(int(config.ema5)),
        ]
        self._rsi = RelativeStrengthIndex(
            int(config.rsi_period),
            ma_type=MovingAverageType.WILDER,
        )
        self._stoch = _StochK(int(config.stoch_period))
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

    def _signals(self, bar: Bar) -> tuple[bool, bool, bool, bool] | None:
        return self._advance(bar, trade=True)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._signals(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        long_entry, short_entry, exit_long, exit_short = signals
        close = bar.close.as_double()
        if (exit_long and is_long) or (exit_short and is_short):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if in_position:
            return
        if long_entry:
            self._enter(OrderSide.BUY, close)
        elif short_entry:
            self._enter(OrderSide.SELL, close)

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
        # Scaled by 100 so an exact boundary touch is not lost to float rounding.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        for ema in self._emas:
            ema.update_raw(close)
        self._rsi.update_raw(close)
        self._stoch.update(high, low, close)
        if not all(e.initialized for e in self._emas) or not self._rsi.initialized:
            return None
        if not self._stoch.initialized:
            return None
        e1, e2, e3, e4, e5 = (e.value for e in self._emas)
        rsi = self._rsi.value
        k = self._stoch.value
        long_ema = e1 > e2 > e3 > e4 > e5
        short_ema = e1 < e2 < e3 < e4 < e5
        exit_long_ema = e2 < e5
        exit_short_ema = e2 > e5
        long_rsi = float(self.config.rsi_long_low) < rsi < float(self.config.rsi_long_high)
        short_rsi = float(self.config.rsi_short_low) < rsi < float(self.config.rsi_short_high)
        exit_long_rsi = rsi > float(self.config.rsi_long_high)
        exit_short_rsi = rsi < float(self.config.rsi_short_low)
        long_stoch = k < float(self.config.stoch_long_max)
        short_stoch = k > float(self.config.stoch_short_min)
        exit_long_stoch = k > float(self.config.stoch_long_exit)
        exit_short_stoch = k < float(self.config.stoch_short_exit)
        is_flat = True
        if trade:
            is_flat = not self.portfolio.is_net_long(
                self.config.instrument_id,
            ) and not self.portfolio.is_net_short(self.config.instrument_id)
        long_entry = long_ema and long_rsi and long_stoch and is_flat
        short_entry = short_ema and short_rsi and short_stoch and is_flat
        exit_long = exit_long_ema or exit_long_rsi or exit_long_stoch
        exit_short = exit_short_ema or exit_short_rsi or exit_short_stoch
        if not trade:
            return False, False, False, False
        return long_entry, short_entry, exit_long, exit_short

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
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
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
        for ema in self._emas:
            ema.reset()
        self._rsi.reset()
        self._stoch.reset()
        self._exit_pending = False
