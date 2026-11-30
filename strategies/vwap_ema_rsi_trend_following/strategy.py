from __future__ import annotations

from datetime import date
from datetime import datetime
from datetime import timedelta
from datetime import timezone

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def entry_signal(close: float, vwap: float, ema: float, rsi: float, threshold: float) -> bool:
    """Return the source strategy's long-only entry decision."""
    return close > vwap and close > ema and rsi > threshold


def exit_levels(
    entry_price: float,
    highest_price: float,
    stop_loss_pct: float,
    take_profit_pct: float,
    trailing_stop_pct: float,
) -> tuple[float, float]:
    """Return the effective stop and fixed take-profit prices for a long position."""
    fixed_stop = entry_price * (1.0 - stop_loss_pct / 100.0)
    trailing_stop = highest_price * (1.0 - trailing_stop_pct / 100.0)
    take_profit = entry_price * (1.0 + take_profit_pct / 100.0)
    return max(fixed_stop, trailing_stop), take_profit


STRATEGY_SLUG = "vwap-ema-rsi-trend-following"


class VwapEmaRsiTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 15
    rsi_length: PositiveInt = 14
    rsi_overbought: float = 45.0
    stop_loss_pct: PositiveFloat = 0.5
    take_profit_pct: PositiveFloat = 3.5
    trailing_stop_pct: PositiveFloat = 1.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class VwapEmaRsiTrendFollowing(Strategy):
    """Long-only daily VWAP, EMA, and RSI trend-following strategy.

    The source enters when close is above session VWAP and EMA while RSI is
    above its threshold. A fixed stop, a fixed take-profit, and a trailing stop
    manage the open position. Exit checks use completed bar extremes.

    Strategy Refactor V3: opening orders go only through the shared managed capital-fraction
    decision with the Runtime exposure snapshot (the source percent-of-equity
    ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). The source fixed and
    trailing stops are kept; a stop breach cancels open orders and latches reduce-only
    closes until flat with nothing pending. After a restart without entry state the levels
    are rebuilt from the actual average entry.
    """

    def __init__(self, config: VwapEmaRsiTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.01 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.01 and 99.99")
        if not 0.01 <= config.trailing_stop_pct <= 99.99:
            raise ValueError("trailing_stop_pct must be between 0.01 and 99.99")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._session_date: date | None = None
        self._session_volume = 0.0
        self._session_price_volume = 0.0
        self._ema_value: float | None = None
        self._ema_seed: list[float] = []
        self._previous_close: float | None = None
        self._rsi_seed_gains: list[float] = []
        self._rsi_seed_losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self._rsi_value: float | None = None
        self._entry_price: float | None = None
        self._highest_price: float | None = None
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
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        vwap = self._update_indicators(bar)
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long and not self._exit_pending and self._entry_price is None:
            # Restart without entry state: rebuild the levels from the actual average fill.
            self._entry_price = self._avg_entry()
            self._highest_price = self._entry_price
        if self._exit_pending or (is_long and self._entry_price is None):
            if self._latch_exit(is_long):
                return
            is_long = False

        if self._has_pending():
            return

        if is_long and self._entry_price is not None:
            self._highest_price = max(self._highest_price or self._entry_price, high)
            stop_price, take_profit_price = exit_levels(
                self._entry_price,
                self._highest_price,
                float(self.config.stop_loss_pct),
                float(self.config.take_profit_pct),
                float(self.config.trailing_stop_pct),
            )
            if low <= stop_price:
                # Fixed or trailing stop: cancel orders and latch reduce-only closes until flat.
                self._entry_price = None
                self._highest_price = None
                self._latch_exit(True)
            elif high >= take_profit_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._entry_price = None
                self._highest_price = None
            return

        self._entry_price = None
        self._highest_price = None
        if (
            vwap is not None
            and self._ema_value is not None
            and self._rsi_value is not None
            and entry_signal(
                close,
                vwap,
                self._ema_value,
                self._rsi_value,
                float(self.config.rsi_overbought),
            )
        ):
            quantity = self._quantity(close)
            if quantity is not None:
                self._entry_price = close
                self._highest_price = high
                self.submit_order(
                    self.order_factory.market(
                        instrument_id=self.config.instrument_id,
                        order_side=OrderSide.BUY,
                        quantity=quantity,
                    ),
                )

    def _update_indicators(self, bar: Bar) -> float | None:
        close = bar.close.as_double()
        self._update_ema(close)
        self._update_rsi(close)

        bar_date = datetime.fromtimestamp(
            bar.ts_event / 1_000_000_000,
            tz=timezone.utc,
        ).date()
        if bar_date != self._session_date:
            self._session_date = bar_date
            self._session_volume = 0.0
            self._session_price_volume = 0.0
        volume = bar.volume.as_double()
        typical_price = (
            bar.high.as_double() + bar.low.as_double() + close
        ) / 3.0
        self._session_volume += volume
        self._session_price_volume += typical_price * volume
        if self._session_volume <= 0.0:
            return None
        return self._session_price_volume / self._session_volume

    def _update_ema(self, close: float) -> None:
        length = int(self.config.ema_length)
        if self._ema_value is None:
            self._ema_seed.append(close)
            if len(self._ema_seed) == length:
                self._ema_value = sum(self._ema_seed) / length
            return
        alpha = 2.0 / (length + 1.0)
        self._ema_value += alpha * (close - self._ema_value)

    def _update_rsi(self, close: float) -> None:
        previous = self._previous_close
        self._previous_close = close
        if previous is None:
            return
        change = close - previous
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        length = int(self.config.rsi_length)
        if self._average_gain is None or self._average_loss is None:
            self._rsi_seed_gains.append(gain)
            self._rsi_seed_losses.append(loss)
            if len(self._rsi_seed_gains) < length:
                return
            self._average_gain = sum(self._rsi_seed_gains) / length
            self._average_loss = sum(self._rsi_seed_losses) / length
        else:
            self._average_gain = ((length - 1) * self._average_gain + gain) / length
            self._average_loss = ((length - 1) * self._average_loss + loss) / length
        if self._average_loss == 0.0:
            self._rsi_value = 100.0 if self._average_gain > 0.0 else 0.0
        else:
            relative_strength = self._average_gain / self._average_loss
            self._rsi_value = 100.0 - 100.0 / (1.0 + relative_strength)

    def _avg_entry(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry on this path.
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _quantity(self, price: float):
        """Size one opening order from the Runtime snapshot (current equity, gross, reservations)."""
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
        self._session_date = None
        self._session_volume = 0.0
        self._session_price_volume = 0.0
        self._ema_value = None
        self._ema_seed.clear()
        self._previous_close = None
        self._rsi_seed_gains.clear()
        self._rsi_seed_losses.clear()
        self._average_gain = None
        self._average_loss = None
        self._rsi_value = None
        self._entry_price = None
        self._highest_price = None
        self._exit_pending = False
        self._deferred_entry = None
