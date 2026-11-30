from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self.period = period
        self._avg_gain: float | None = None
        self._avg_loss: float | None = None
        self._previous_close: float | None = None
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        if self._previous_close is None:
            self._previous_close = close
            return None
        change = close - self._previous_close
        self._previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._avg_gain is None:
            self._avg_gain = gain
            self._avg_loss = loss
            return None
        self._avg_gain = (self._avg_gain * (self.period - 1) + gain) / self.period
        self._avg_loss = (self._avg_loss * (self.period - 1) + loss) / self.period
        if self._avg_loss == 0:
            self.value = 100.0 if self._avg_gain > 0 else 0.0
        else:
            rs = self._avg_gain / self._avg_loss
            self.value = 100.0 - (100.0 / (1.0 + rs))
        return self.value

    def reset(self) -> None:
        self._avg_gain = None
        self._avg_loss = None
        self._previous_close = None
        self.value = None


STRATEGY_SLUG = "rsi2-short-trail-reversal"


class Rsi2ShortTrailReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 2
    rsi_short_threshold: PositiveFloat = 90.0
    trail_points_wide: PositiveFloat = 200.0
    trail_points_mid: PositiveFloat = 100.0
    trail_points_tight: PositiveFloat = 80.0
    trail_offset: PositiveFloat = 20.0
    max_bars_in_trade: PositiveInt = 3
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Rsi2ShortTrailReversal(Strategy):
    """RSI(2) short-only extreme reversal with ratcheting trail stop.

    FMZ index 4952 (相对强弱RSI反转策略RSI-Reversal-Trading-Strategy.md). Executable Pine
    only enables the short branch: ``short = rsi >= 90``; stop at signal-bar ``high``;
    ``strategy.exit`` trail with ``trail_points`` 200/100/80 by RSI zone;
    ``strategy.cancel_all`` when ``barssince(short) > 3`` and signal off. Long block
    commented out. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and exposure gate; stop and
    timeout exits latch reduce-only closes until flat with no entry on that bar.
    """

    def __init__(self, config: Rsi2ShortTrailReversalConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_equivalent_leverage is None or config.max_equivalent_leverage <= 0.0:
            raise ValueError("max_equivalent_leverage must be positive")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self.signal_bar_type = config.bar_type
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._stop_price = 0.0
        self._bars_since_signal = 0
        self._in_short_setup = False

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
        iid = self.config.instrument_id
        if self._exit_pending and self._latch_exit(
            self.portfolio.is_net_short(iid) or self.portfolio.is_net_long(iid),
        ):
            return
        if state is None:
            return
        is_short = self.portfolio.is_net_short(iid)
        high = bar.high.as_double()
        if is_short:
            if high >= self._stop_price:
                # Also covers a restart with no recorded stop (0.0): close rather than hold.
                self._reset_trade_state()
                self._latch_exit(True)
                return
            else:
                trail = self._trail_distance(state["rsi"])
                candidate = high + trail
                if self._stop_price <= 0.0 or candidate < self._stop_price:
                    self._stop_price = candidate
        if is_short and state["bars_since"] > int(self.config.max_bars_in_trade) and not state["short"]:
            self._reset_trade_state()
            self._latch_exit(True)
            return
        if self._has_pending():
            return
        if state["short"] and not is_short:
            self._stop_price = high
            self._bars_since_signal = 0
            self._in_short_setup = True
            self._enter_short(bar.close.as_double())

    def _trail_distance(self, rsi: float) -> float:
        # Pine order: ``if rsi <= 30`` before ``else if rsi <= 20`` (80 branch unreachable).
        if rsi <= 30.0:
            return float(self.config.trail_points_mid) + float(self.config.trail_offset)
        return float(self.config.trail_points_wide) + float(self.config.trail_offset)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool | int] | None:
        close = bar.close.as_double()
        rsi_val = self._rsi.update(close)
        if rsi_val is None:
            return None
        short_sig = rsi_val >= float(self.config.rsi_short_threshold)
        if short_sig:
            self._bars_since_signal = 0
        elif self._in_short_setup:
            self._bars_since_signal += 1
        if not trade:
            return None
        return {"rsi": rsi_val, "short": short_sig, "bars_since": self._bars_since_signal}

    def _enter_short(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=quantity,
            ),
        )

    def _reset_trade_state(self) -> None:
        self._stop_price = 0.0
        self._bars_since_signal = 0
        self._in_short_setup = False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self._exit_pending = False
        self._rsi.reset()
        self._reset_trade_state()
