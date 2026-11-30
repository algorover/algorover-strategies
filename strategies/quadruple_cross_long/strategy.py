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
from nautilus_trader.indicators import ExponentialMovingAverage, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "quadruple-cross-long"


class QuadrupleCrossLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_slow_length: PositiveInt = 200
    ema_fast_length: PositiveInt = 20
    rsi_length: PositiveInt = 14
    bb_length: PositiveInt = 20
    bb_multiplier: PositiveFloat = 2.5
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class QuadrupleCrossLong(Strategy):
    """Multi-indicator long-only entries with grouped exit closes.

    FMZ index 3197 (Quadruple-Crossing-Strategy.md). Buy when five core filters
    align, or on independent EMA20 stretch / lower-Bollinger touches. Sell closes
    long only. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). The source has no loss exit, so ``stop_loss_pct``
    closes when a completed bar low breaches that distance from the actual average entry
    (also after a restart); a net position without a strategy position record is closed.
    The stop exit latches until flat with nothing pending.
    """

    def __init__(self, config: QuadrupleCrossLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema200 = ExponentialMovingAverage(config.ema_slow_length)
        self._ema20 = ExponentialMovingAverage(config.ema_fast_length)
        self._rsi = RelativeStrengthIndex(config.rsi_length)
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._macd_fast = ExponentialMovingAverage(config.macd_fast)
        self._macd_slow = ExponentialMovingAverage(config.macd_slow)
        self._macd_signal_ema = ExponentialMovingAverage(config.macd_signal)
        self._macd_line: float | None = None
        self._signal_line: float | None = None
        self._hist: float | None = None
        self._prev_close: float | None = None
        self._prev_rsi: float | None = None
        self._prev_volume: float | None = None
        self._prev_volume2: float | None = None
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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        snap = self._update(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        risk_hit = is_long and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(is_long):
                return
            is_long = False
        if snap is None or self._has_pending():
            return
        close = snap["close"]
        buy = self._buy_signal(snap)
        sell = self._sell_signal(snap)
        if buy and not is_long:
            self._enter(OrderSide.BUY, close)
        elif sell and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _buy_signal(self, snap: dict) -> bool:
        price = snap["close"]
        ema200 = snap["ema200"]
        ema20 = snap["ema20"]
        core = (
            ((price > ema200 and (price - ema200) / ema200 <= 0.05) or price == ema200)
            and price > snap["prev_close"]
            and snap["vol"] > snap["prev_vol"]
            and snap["prev_vol"] > snap["prev_vol2"]
            and snap["rsi"] > 35.0
            and snap["rsi"] > snap["prev_rsi"]
            and snap["macd"] > snap["signal"]
            and snap["hist"] > 0.0
        )
        stretch = price < ema20 and (price - ema20) / ema20 <= -0.14
        bb_touch = price < snap["lower_bb"]
        return core or stretch or bb_touch

    def _sell_signal(self, snap: dict) -> bool:
        price = snap["close"]
        ema200 = snap["ema200"]
        ema20 = snap["ema20"]
        core = (
            ((price < ema200 and (price - ema200) / ema200 >= -0.03) or price == ema200)
            and price < snap["prev_close"]
            and snap["vol"] > snap["prev_vol"]
            and snap["prev_vol"] > snap["prev_vol2"]
            and snap["rsi"] < 65.0
            and snap["rsi"] < snap["prev_rsi"]
            and snap["macd"] < snap["signal"]
            and snap["hist"] < 0.0
        )
        stretch = price > ema20 and (price - ema20) / ema20 >= 0.19
        bb_touch = price > snap["upper_bb"]
        return core or stretch or bb_touch

    def _update(self, bar: Bar) -> dict | None:
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        self._ema200.update_raw(close)
        self._ema20.update_raw(close)
        self._rsi.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        if not self._macd_fast.initialized or not self._macd_slow.initialized:
            self._prev_close = close
            self._prev_rsi = self._rsi.value if self._rsi.initialized else None
            self._prev_volume2 = self._prev_volume
            self._prev_volume = volume
            return None
        macd_line = self._macd_fast.value - self._macd_slow.value
        self._macd_line = macd_line
        self._macd_signal_ema.update_raw(macd_line)
        if not self._macd_signal_ema.initialized:
            self._prev_close = close
            self._prev_rsi = self._rsi.value if self._rsi.initialized else None
            self._prev_volume2 = self._prev_volume
            self._prev_volume = volume
            return None
        signal_line = self._macd_signal_ema.value
        hist = macd_line - signal_line
        self._closes.append(close)
        if (
            not self._ema200.initialized
            or not self._ema20.initialized
            or not self._rsi.initialized
            or len(self._closes) < int(self.config.bb_length)
            or self._prev_close is None
            or self._prev_rsi is None
            or self._prev_volume is None
            or self._prev_volume2 is None
        ):
            self._prev_close = close
            self._prev_rsi = self._rsi.value
            self._prev_volume2 = self._prev_volume
            self._prev_volume = volume
            return None
        closes = list(self._closes)
        sma = sum(closes) / len(closes)
        variance = sum((x - sma) ** 2 for x in closes) / len(closes)
        std = math.sqrt(variance)
        upper_bb = sma + float(self.config.bb_multiplier) * std
        lower_bb = sma - float(self.config.bb_multiplier) * std
        snap = {
            "close": close,
            "prev_close": self._prev_close,
            "ema200": self._ema200.value,
            "ema20": self._ema20.value,
            "rsi": self._rsi.value,
            "prev_rsi": self._prev_rsi,
            "vol": volume,
            "prev_vol": self._prev_volume,
            "prev_vol2": self._prev_volume2,
            "macd": macd_line,
            "signal": signal_line,
            "hist": hist,
            "upper_bb": upper_bb,
            "lower_bb": lower_bb,
        }
        self._prev_close = close
        self._prev_rsi = self._rsi.value
        self._prev_volume2 = self._prev_volume
        self._prev_volume = volume
        return snap

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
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
        self._ema200.reset()
        self._ema20.reset()
        self._rsi.reset()
        self._closes.clear()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal_ema.reset()
        self._macd_line = None
        self._signal_line = None
        self._hist = None
        self._prev_close = None
        self._prev_rsi = None
        self._prev_volume = None
        self._prev_volume2 = None
        self._exit_pending = False
