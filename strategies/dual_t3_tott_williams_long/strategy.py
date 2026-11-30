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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _TillsonT3:
    def __init__(self, length: int, volume_factor: float) -> None:
        self._emas = [ExponentialMovingAverage(length) for _ in range(4)]
        b = volume_factor
        b3 = b * b * b
        self._c1 = -b3
        self._c2 = 3.0 * b * b + 3.0 * b3
        self._c3 = -6.0 * b * b - 3.0 * b - 3.0 * b3
        self._c4 = 1.0 + 3.0 * b + b3 + 3.0 * b * b

    def update(self, price: float) -> float | None:
        stage = price
        values: list[float] = []
        for ema in self._emas:
            ema.update_raw(stage)
            if not ema.initialized:
                return None
            values.append(float(ema.value))
            stage = float(ema.value)
        return self._c1 * values[3] + self._c2 * values[2] + self._c3 * values[1] + self._c4 * values[0]

    def reset(self) -> None:
        for ema in self._emas:
            ema.reset()


class _TottBands:
    """Twin Optimized Trend Tracker upper/lower bands from Pine TOTT."""

    def __init__(self, length: int, percent: float, coeff: float) -> None:
        self._length = length
        self._percent = percent
        self._coeff = coeff
        self._up_moves: deque[float] = deque(maxlen=9)
        self._down_moves: deque[float] = deque(maxlen=9)
        self._prev_close: float | None = None
        self._var = 0.0
        self._long_stop: float | None = None
        self._short_stop: float | None = None
        self._direction = 1

    def update(self, close: float) -> tuple[float, float] | None:
        if self._prev_close is not None:
            self._up_moves.append(max(close - self._prev_close, 0.0))
            self._down_moves.append(max(self._prev_close - close, 0.0))
        self._prev_close = close
        if len(self._up_moves) < 9:
            return None

        up_sum = sum(self._up_moves)
        down_sum = sum(self._down_moves)
        denom = up_sum + down_sum
        cmo = (up_sum - down_sum) / denom if denom > 0.0 else 0.0
        alpha = 2.0 / (self._length + 1.0)
        weight = alpha * abs(cmo)
        self._var = weight * close + (1.0 - weight) * (self._var if self._var else close)
        mavg = self._var

        fark = mavg * self._percent * 0.01
        raw_long = mavg - fark
        raw_short = mavg + fark
        prev_long = self._long_stop if self._long_stop is not None else raw_long
        prev_short = self._short_stop if self._short_stop is not None else raw_short
        long_stop = max(raw_long, prev_long) if mavg > prev_long else raw_long
        short_stop = min(raw_short, prev_short) if mavg < prev_short else raw_short
        if self._direction == -1 and mavg > prev_short:
            self._direction = 1
        elif self._direction == 1 and mavg < prev_long:
            self._direction = -1
        mt = long_stop if self._direction == 1 else short_stop
        if mavg > mt:
            ott = mt * (200.0 + self._percent) / 200.0
        else:
            ott = mt * (200.0 - self._percent) / 200.0
        self._long_stop = long_stop
        self._short_stop = short_stop
        return ott * (1.0 + self._coeff), ott * (1.0 - self._coeff)

    def reset(self) -> None:
        self._up_moves.clear()
        self._down_moves.clear()
        self._prev_close = None
        self._var = 0.0
        self._long_stop = None
        self._short_stop = None
        self._direction = 1


STRATEGY_SLUG = "dual-t3-tott-williams-long"


class DualT3TottWilliamsLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    t3_length: PositiveInt = 5
    t3_opt: PositiveFloat = 0.1
    tott_length: PositiveInt = 5
    tott_opt: PositiveFloat = 0.1
    tott_coeff: PositiveFloat = 0.006
    t3_length_exit: PositiveInt = 5
    t3_opt_exit: PositiveFloat = 0.1
    tott_length_exit: PositiveInt = 5
    tott_opt_exit: PositiveFloat = 0.1
    tott_coeff_exit: PositiveFloat = 0.006
    williams_length: PositiveInt = 3
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.39


class DualT3TottWilliamsLong(Strategy):
    """Dual Tillson T3 and TOTT long-only with Williams %R filter.

    FMZ index 5436 (趋势追踪优化双T3指标策略-Optimized-Dual-T3-Trend-Tracking-Strategy.md).
    Enter long when buy T3 exceeds TOTT upper band and Williams %R > -20; close long
    when sell T3 falls below TOTT lower band and Williams %R > -70. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Long entries go only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot. The added ``stop_loss_pct`` loss exit (not in the
    source) closes reduce-only when a completed bar low breaches the percentage below
    the actual average entry, then latches (cancel open orders, keep closing) until
    flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, stop_loss_pct loss
    exit and exit latch.
    """

    def __init__(self, config: DualT3TottWilliamsLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._t3_buy = _TillsonT3(int(config.t3_length), float(config.t3_opt))
        self._t3_sell = _TillsonT3(int(config.t3_length_exit), float(config.t3_opt_exit))
        self._tott_buy = _TottBands(
            int(config.tott_length),
            float(config.tott_opt),
            float(config.tott_coeff),
        )
        self._tott_sell = _TottBands(
            int(config.tott_length_exit),
            float(config.tott_opt_exit),
            float(config.tott_coeff_exit),
        )
        wl = int(config.williams_length)
        self._highs: deque[float] = deque(maxlen=wl)
        self._lows: deque[float] = deque(maxlen=wl)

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
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        stop_hit = is_long and self._stop_hit(bar.low.as_double())
        if self._exit_pending or stop_hit:
            if self._latch_exit(is_long):
                return
            is_long = False
        if signals is None or self._has_pending():
            return
        if signals["long"] and not is_long:
            self._enter(close)
        elif signals["close_long"] and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._highs.append(high)
        self._lows.append(low)

        t3_buy = self._t3_buy.update(close)
        t3_sell = self._t3_sell.update(close)
        tott_buy = self._tott_buy.update(close)
        tott_sell = self._tott_sell.update(close)
        if None in (t3_buy, t3_sell, tott_buy, tott_sell):
            return None
        if len(self._highs) < int(self.config.williams_length):
            return None

        highest = max(self._highs)
        lowest = min(self._lows)
        if highest == lowest:
            return None
        williams_r = -100.0 * (highest - close) / (highest - lowest)
        ott_up, _ = tott_buy
        _, ott_dn_s = tott_sell
        long_sig = t3_buy > ott_up and williams_r > -20.0
        close_sig = t3_sell < ott_dn_s and williams_r > -70.0
        if not trade:
            return None
        return {"long": long_sig, "close_long": close_sig}

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until flat with nothing pending."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.BUY,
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
        self._t3_buy.reset()
        self._t3_sell.reset()
        self._tott_buy.reset()
        self._tott_sell.reset()
        self._highs.clear()
        self._lows.clear()
        self._exit_pending = False
