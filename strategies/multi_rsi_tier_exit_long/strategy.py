from __future__ import annotations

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
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "multi-rsi-tier-exit-long"


def stop_loss_hit(side: int, avg_entry: float | None, high: float, low: float, pct: float) -> bool:
    """Percent stop from the actual average fill; a position without one fails closed.

    Compared scaled by 100 so a touch exactly at the level is not lost to float rounding.
    """
    if side == 0:
        return False
    if avg_entry is None or avg_entry <= 0.0:
        return True
    if side > 0:
        return low * 100.0 <= avg_entry * (100.0 - pct)
    return high * 100.0 >= avg_entry * (100.0 + pct)


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self.period = period
        self._avg_gain: float | None = None
        self._avg_loss: float | None = None
        self._prev_close: float | None = None
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        if self._prev_close is None:
            self._prev_close = close
            return None
        change = close - self._prev_close
        self._prev_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._avg_gain is None:
            self._pending_gains: deque[float] = deque(maxlen=self.period)
            self._pending_losses: deque[float] = deque(maxlen=self.period)
            self._pending_gains.append(gain)
            self._pending_losses.append(loss)
            if len(self._pending_gains) < self.period:
                return None
            self._avg_gain = sum(self._pending_gains) / self.period
            self._avg_loss = sum(self._pending_losses) / self.period
        else:
            self._avg_gain = (self._avg_gain * (self.period - 1) + gain) / self.period
            self._avg_loss = (self._avg_loss * (self.period - 1) + loss) / self.period
        if self._avg_loss == 0.0:
            self.value = 100.0 if self._avg_gain > 0.0 else 0.0
        else:
            rs = self._avg_gain / self._avg_loss
            self.value = 100.0 - (100.0 / (1.0 + rs))
        return self.value

    def reset(self) -> None:
        self._avg_gain = None
        self._avg_loss = None
        self._prev_close = None
        self.value = None


class MultiRsiTierExitLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    use_rsi_1: bool = True
    rsi_1_period: PositiveInt = 4
    rsi_1_limit: PositiveFloat = 20.0
    use_rsi_2: bool = True
    rsi_2_period: PositiveInt = 7
    rsi_2_limit: PositiveFloat = 25.0
    use_rsi_3: bool = True
    rsi_3_period: PositiveInt = 14
    rsi_3_limit: PositiveFloat = 30.0
    use_rsi_4: bool = False
    rsi_4_period: PositiveInt = 21
    rsi_4_limit: PositiveFloat = 35.0
    use_rsi_5: bool = False
    rsi_5_period: PositiveInt = 28
    rsi_5_limit: PositiveFloat = 40.0
    use_color_filter: bool = False
    allow_long: bool = True
    allow_short: bool = False
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MultiRsiTierExitLong(Strategy):
    """Noro Symphony multi-RSI long with tier-specific exit.

    FMZ index 4174 — 多重RSI指标交易策略Multi-RSI-Indicators-Trading-Strategy.md.
    Pine Noro Symphony v1.1: any enabled RSI below its limit triggers long when
    ``close < open`` or color filter is off; ``str`` tracks the highest tier hit
    and exit closes when that tier's RSI rises above its limit. Long-only.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. Calendar window and
    pyramiding omitted.

    Changelog 2026-09-26: Strategy Refactor V3. One long position sized by the
    shared managed capital-fraction decision against the Runtime exposure
    snapshot (``order_fraction`` replaces the account-balance
    ``notional_fraction``). Added ``stop_loss_pct`` loss exit from the actual
    average fill on completed bars; it (or a position without an average entry,
    e.g. after a restart) cancels open orders and latches reduce-only closes
    until flat with nothing pending.
    """

    def __init__(self, config: MultiRsiTierExitLongConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsis = [
            _WilderRsi(int(config.rsi_1_period)),
            _WilderRsi(int(config.rsi_2_period)),
            _WilderRsi(int(config.rsi_3_period)),
            _WilderRsi(int(config.rsi_4_period)),
            _WilderRsi(int(config.rsi_5_period)),
        ]
        self._use_flags = (
            config.use_rsi_1,
            config.use_rsi_2,
            config.use_rsi_3,
            config.use_rsi_4,
            config.use_rsi_5,
        )
        self._limits = (
            float(config.rsi_1_limit),
            float(config.rsi_2_limit),
            float(config.rsi_3_limit),
            float(config.rsi_4_limit),
            float(config.rsi_5_limit),
        )
        self._signal_tier = 0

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
        state = self._advance(bar, trade=True)
        if state is None:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending or (is_long and self._stop_required(bar)):
            self._latch_exit()
            return
        if is_long and state["exit"]:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending():
            return
        if not is_long and state["entry"] and self.config.allow_long:
            self._enter(bar.close.as_double())

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        values: list[float | None] = []
        for rsi in self._rsis:
            values.append(rsi.update(close))
        if any(v is None for v in values):
            return None

        ups: list[bool] = []
        for idx, (val, use_flag, limit) in enumerate(
            zip(values, self._use_flags, self._limits, strict=True),
        ):
            assert val is not None
            ups.append(use_flag and val < limit)

        if ups[4]:
            self._signal_tier = 5
        elif ups[3]:
            self._signal_tier = 4
        elif ups[2]:
            self._signal_tier = 3
        elif ups[1]:
            self._signal_tier = 2
        elif ups[0]:
            self._signal_tier = 1

        up = any(ups)
        exit_sig = False
        if self._signal_tier > 0:
            tier_idx = self._signal_tier - 1
            tier_val = values[tier_idx]
            assert tier_val is not None
            exit_sig = tier_val > self._limits[tier_idx]

        candle_ok = (close < open_) or (not self.config.use_color_filter)
        entry = trade and up and candle_ok
        if not trade:
            return None
        return {"entry": entry, "exit": exit_sig}

    def _stop_required(self, bar: Bar) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return stop_loss_hit(
            1, avg, bar.high.as_double(), bar.low.as_double(), float(self.config.stop_loss_pct),
        )

    def _latch_exit(self) -> None:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending."""
        instrument_id = self.config.instrument_id
        self._exit_pending = True
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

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
            reserved = snapshot.reserved_open_order_exposure
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=reserved,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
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
                "reserved_open_order_exposure": reserved,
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
        for rsi in self._rsis:
            rsi.reset()
        self._signal_tier = 0
        self._exit_pending = False
