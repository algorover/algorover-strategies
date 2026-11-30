from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _EvergetJma:
    """Pine Everget Jurik MA with phase and power inputs."""

    def __init__(self, length: int, phase: int, power: int) -> None:
        if phase < -100:
            phase_ratio = 0.5
        elif phase > 100:
            phase_ratio = 2.5
        else:
            phase_ratio = phase / 100.0 + 1.5
        self.phase_ratio = phase_ratio
        self.beta = 0.45 * (length - 1) / (0.45 * (length - 1) + 2)
        self.alpha = self.beta**power
        self.e0: float | None = None
        self.e1: float | None = None
        self.e2: float | None = None
        self.jma: float | None = None
        self.initialized = False

    def update(self, src: float) -> float | None:
        if self.e0 is None:
            self.e0 = src
            self.e1 = 0.0
            self.e2 = 0.0
            self.jma = 0.0
            return None
        e0_prev = self.e0
        e1_prev = self.e1 or 0.0
        e2_prev = self.e2 or 0.0
        jma_prev = self.jma or 0.0
        e0 = (1.0 - self.alpha) * src + self.alpha * e0_prev
        e1 = (src - e0) * (1.0 - self.beta) + self.beta * e1_prev
        e2 = (e0 + self.phase_ratio * e1 - jma_prev) * (1.0 - self.alpha) ** 2 + (
            self.alpha**2
        ) * e2_prev
        jma = e2 + jma_prev
        self.e0, self.e1, self.e2, self.jma = e0, e1, e2, jma
        if not self.initialized:
            self.initialized = True
            return None
        return jma

    def reset(self) -> None:
        self.e0 = None
        self.e1 = None
        self.e2 = None
        self.jma = None
        self.initialized = False


STRATEGY_SLUG = "ma-slope-roc-bracket-flip"


class MaSlopeRocBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 56
    jma_length: PositiveInt = 10
    jma_phase: PositiveInt = 50
    jma_power: PositiveInt = 1
    atr_length: PositiveInt = 14
    roc_length: PositiveInt = 12
    pct_change_threshold: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 2.0
    take_profit_pct: PositiveFloat = 900.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MaSlopeRocBracketFlip(Strategy):
    """EMA slope angle with ROC volatility filter and percent brackets.

    FMZ index 5399 (趋势角度均线交叉策略Trend-Angle-Moving-Average-Crossover-Strategy.md).
    Executable Pine: long when EMA(56) slope angle >= 0 and smoothed ROC magnitude exceeds
    half of ``pcntChange``; short when slope <= 0 with the same ROC gate; sticky
    ``strategy.entry`` with 2% stop and 900% take-profit brackets. Source ``period: 1d``
    → ``1-DAY-LAST-EXTERNAL``. JMA slope is computed but not wired to entries in Pine.

    Strategy Refactor V3: opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (legacy
    ``notional_fraction`` 0.30 maps to ``order_fraction`` 0.30 at venue leverage 1).
    The 2% stop / 900% take-profit brackets are anchored to the actual average entry
    price of the cached position (restart-safe) and checked on completed bars; a
    breach cancels open orders and closes reduce-only through a persistent latch until
    actually flat with nothing pending, with no entry on that path. A position without
    a strategy position record is closed. An opposite signal closes the open position
    reduce-only first and defers the new entry until ``on_position_closed`` proves the
    account flat with no pending orders.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, avg-fill brackets, exit
    latch and close-then-open flip.
    """

    def __init__(self, config: MaSlopeRocBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._jma = _EvergetJma(int(config.jma_length), int(config.jma_phase), int(config.jma_power))
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._roc_ema = ExponentialMovingAverage(max(1, int(config.roc_length) // 2))
        self._close_history: deque[float] = deque(maxlen=int(config.roc_length) + 1)
        self._ema_prev: float | None = None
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
        long_sig = bool(signals and signals["long"])
        short_sig = bool(signals and signals["short"])
        self._trade(bar, long_sig, short_sig)

    def _trade(self, bar: Bar, long_signal: bool, short_signal: bool) -> None:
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
            is_long = is_short = in_position = False
        if self._has_pending():
            return
        close = bar.close.as_double()
        if long_signal and not is_long:
            side = OrderSide.BUY
        elif short_signal and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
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
        """Percent stop/take-profit bracket from the actual average entry (scaled by 100)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        sl = float(self.config.stop_loss_pct)
        tp = float(self.config.take_profit_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - sl) or high * 100.0 >= entry * (100.0 + tp)
        return high * 100.0 >= entry * (100.0 + sl) or low * 100.0 <= entry * (100.0 - tp)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _angle(self, current: float, previous: float, atr_val: float) -> float:
        if atr_val <= 0.0:
            return 0.0
        return (180.0 / math.pi) * math.atan((current - previous) / atr_val)

    def _is_moving(self, emaroc: float) -> bool:
        half = float(self.config.pct_change_threshold) / 2.0
        return emaroc > half or emaroc < -half

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        ohlc4 = (open_px + high + low + close) / 4.0

        self._jma.update(ohlc4)
        self._ema.update_raw(ohlc4)
        self._atr.handle_bar(bar)
        self._close_history.append(close)

        if not self._ema.initialized or not self._atr.initialized:
            return None
        ema_val = float(self._ema.value)
        ema_prev = self._ema_prev
        self._ema_prev = ema_val
        if ema_prev is None or len(self._close_history) <= int(self.config.roc_length):
            return None

        old_close = self._close_history[0]
        if old_close == 0.0:
            return None
        roc = 100.0 * (close - old_close) / old_close
        self._roc_ema.update_raw(roc)
        if not self._roc_ema.initialized:
            return None

        ma_slope = self._angle(ema_val, ema_prev, float(self._atr.value))
        moving = self._is_moving(float(self._roc_ema.value))
        if not trade:
            return None
        long_sig = ma_slope >= 0.0 and moving
        short_sig = ma_slope <= 0.0 and moving
        return {"long": long_sig, "short": short_sig}

    def _snapshot(self) -> dict[str, float] | None:
        if not self._ema.initialized or not self._atr.initialized or not self._roc_ema.initialized:
            return None
        return {
            "ema": float(self._ema.value),
            "atr": float(self._atr.value),
            "emaroc": float(self._roc_ema.value),
        }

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

    def _qty(self, price: float, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                strategy_size_multiplier=strategy_size_multiplier,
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
        self._jma.reset()
        self._ema.reset()
        self._atr.reset()
        self._roc_ema.reset()
        self._close_history.clear()
        self._ema_prev = None
        self._exit_pending = False
        self._deferred_entry = None
