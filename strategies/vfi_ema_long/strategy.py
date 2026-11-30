from __future__ import annotations

import math
from collections import deque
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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "vfi-ema-long"


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class VfiEmaLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    vfi_length: PositiveInt = 8
    vfi_coef: PositiveFloat = 0.2
    vfi_vol_cutoff: PositiveFloat = 2.5
    vfi_smooth_len: PositiveInt = 3
    buy_line: float = -4.0
    sell_line: float = 5.0
    stop_loss_pct: PositiveFloat = 5.0
    long_ema_length: PositiveInt = 200
    short_ema_length: PositiveInt = 50
    warmup_days: PositiveInt = 60
    loss_exit_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class VfiEmaLong(Strategy):
    """VFI buy-line crossover long with EMA trend filter and sell-line exits.

    FMZ index 3002 (基于交易量指标的趋势跟踪策略Trend-Following-Strategy-Based-on-Volume-Flow-Indicator.md).
    Executable Pine is long-only: ``crossover(vfi, buy_line)`` with ``shortEMA1 >= longEMA``;
    exits on ``crossunder(vfi, sell_line)`` when close is above entry (TP) or below the
    percent stop. Short EMA2 and plot-only MA inputs are omitted.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). The source stop only fires
    on a sell-line cross, so a ``loss_exit_pct`` backstop from the actual average fill
    (``avg_px_open``) is checked on every completed bar; it cancels open orders and
    closes reduce-only, latched until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing (replaces
    ``notional_fraction``) and percent loss-exit backstop with exit latch.
    """

    def __init__(self, config: VfiEmaLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0 or not 0.1 <= config.loss_exit_pct < 100.0:
            raise ValueError("stop_loss_pct and loss_exit_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._long_ema = ExponentialMovingAverage(int(config.long_ema_length))
        self._short_ema = ExponentialMovingAverage(int(config.short_ema_length))
        self._prev_hlc3: float | None = None
        self._inter_history: deque[float] = deque(maxlen=30)
        self._vol_lag_history: deque[float] = deque(maxlen=int(config.vfi_length))
        self._vcp_history: deque[float] = deque(maxlen=int(config.vfi_length))
        self._prev_volume: float | None = None
        self._svfi_ema: float | None = None
        self._prev_vfi: float | None = None
        self._vfi_ready = False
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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        prior_vfi = self._prev_vfi
        self._advance(bar)
        in_long = self.portfolio.is_net_long(self.config.instrument_id)
        stop_hit = in_long and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_long):
                return
        if self._has_pending() or prior_vfi is None or not self._vfi_ready:
            return
        if not self._long_ema.initialized or not self._short_ema.initialized:
            return

        close = bar.close.as_double()
        vfi = float(self._prev_vfi)
        short_ema = float(self._short_ema.value)
        long_ema = float(self._long_ema.value)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        entry_price = float(positions[0].avg_px_open) if positions else 0.0

        long_sig = crossed_over(prior_vfi, self.config.buy_line, vfi, self.config.buy_line)
        sell_cross = crossed_under(prior_vfi, self.config.sell_line, vfi, self.config.sell_line)

        if sell_cross and is_long:
            stop_price = entry_price * (1.0 - self.config.stop_loss_pct * 0.01)
            if close > entry_price or close < stop_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                is_long = False

        if long_sig and short_ema >= long_ema and not is_long:
            self._enter(OrderSide.BUY, close)

    def _advance(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        hlc3 = (high + low + close) / 3.0
        self._long_ema.update_raw(close)
        self._short_ema.update_raw(close)

        if self._prev_hlc3 is not None and self._prev_hlc3 > 0.0 and hlc3 > 0.0:
            inter = math.log(hlc3) - math.log(self._prev_hlc3)
            self._inter_history.append(inter)
            if len(self._inter_history) >= 30:
                mean = sum(self._inter_history) / len(self._inter_history)
                var = sum((x - mean) ** 2 for x in self._inter_history) / len(self._inter_history)
                v_inter = math.sqrt(var)
                cut_off = self.config.vfi_coef * v_inter * close
                mf = hlc3 - self._prev_hlc3
                if self._prev_volume is not None:
                    self._vol_lag_history.append(self._prev_volume)
                if len(self._vol_lag_history) >= int(self.config.vfi_length):
                    v_ave = sum(self._vol_lag_history) / len(self._vol_lag_history)
                    if v_ave > 0.0:
                        v_max = v_ave * self.config.vfi_vol_cutoff
                        v_c = min(volume, v_max)
                        if mf > cut_off:
                            v_cp = v_c
                        elif mf < -cut_off:
                            v_cp = -v_c
                        else:
                            v_cp = 0.0
                        self._vcp_history.append(v_cp)
                        if len(self._vcp_history) >= int(self.config.vfi_length):
                            s_vfi = sum(self._vcp_history) / v_ave
                            self._svfi_ema = ema_next(
                                self._svfi_ema,
                                s_vfi,
                                int(self.config.vfi_smooth_len),
                            )
                            if self._svfi_ema is not None:
                                self._prev_vfi = self._svfi_ema
                                self._vfi_ready = True
        self._prev_hlc3 = hlc3
        self._prev_volume = volume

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
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.loss_exit_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._long_ema.reset()
        self._short_ema.reset()
        self._prev_hlc3 = None
        self._inter_history.clear()
        self._vol_lag_history.clear()
        self._vcp_history.clear()
        self._prev_volume = None
        self._svfi_ema = None
        self._prev_vfi = None
        self._vfi_ready = False
        self._exit_pending = False
