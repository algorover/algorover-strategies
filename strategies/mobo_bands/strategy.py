from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "mobo-bands"


class MoboBandsStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configure the hourly DPO-based Mobo Bands strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    dpo_length: PositiveInt = 13
    mobo_length: PositiveInt = 10
    num_dev_down: float = -0.8
    num_dev_up: float = 0.8
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0075


class MoboBandsStrategy(Strategy):
    """Reverse positions on alternating DPO band breakouts.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the fixed
    1-unit trade size, doubled on reversal). An opposite signal closes reduce-only first
    and opens only in ``on_position_closed`` once flat with nothing pending. The source
    has no loss exit, so ``stop_loss_pct`` closes when a completed bar breaches that
    distance from the actual average entry (also after a restart); a net position without
    a strategy position record is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: MoboBandsStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._price_shift = int(config.dpo_length / 2 + 1)
        self._prices: deque[float] = deque(
            maxlen=self._price_shift + config.dpo_length,
        )
        self._dpo_values: deque[float] = deque(maxlen=config.mobo_length)
        self._previous_dpo: float | None = None
        self._previous_upper: float | None = None
        self._previous_lower: float | None = None
        self._last_signal = 0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_state(self._hl2(data))

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        signal = self._update_state(self._hl2(bar))
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signal == 0 or self._has_pending():
            return

        current_direction = 1 if is_long else -1 if is_short else 0
        if signal == current_direction:
            return
        side = OrderSide.BUY if signal == 1 else OrderSide.SELL
        close = bar.close.as_double()
        if current_direction == -signal:
            self._flip(side, close)
        else:
            self._enter(side, close)

    @staticmethod
    def _hl2(bar: Bar) -> float:
        """Return the source script's high-low midpoint."""
        return (bar.high.as_double() + bar.low.as_double()) / 2.0

    def _update_state(self, price: float) -> int:
        """Update shifted DPO windows and return an alternating breakout."""
        self._prices.append(price)
        required_prices = self._price_shift + self.config.dpo_length
        if len(self._prices) < required_prices:
            return 0

        shifted_prices = list(self._prices)[: self.config.dpo_length]
        shifted_sma = sum(shifted_prices) / self.config.dpo_length
        dpo = price - shifted_sma
        self._dpo_values.append(dpo)
        if len(self._dpo_values) < self.config.mobo_length:
            return 0

        midline = sum(self._dpo_values) / self.config.mobo_length
        variance = sum((value - midline) ** 2 for value in self._dpo_values) / self.config.mobo_length
        standard_deviation = sqrt(variance)
        lower = midline + self.config.num_dev_down * standard_deviation
        upper = midline + self.config.num_dev_up * standard_deviation

        signal = self._cross_signal(
            dpo=dpo,
            upper=upper,
            lower=lower,
            previous_dpo=self._previous_dpo,
            previous_upper=self._previous_upper,
            previous_lower=self._previous_lower,
            last_signal=self._last_signal,
        )
        self._previous_dpo = dpo
        self._previous_upper = upper
        self._previous_lower = lower
        if signal != 0:
            self._last_signal = signal
        return signal

    @staticmethod
    def _cross_signal(
        *,
        dpo: float,
        upper: float,
        lower: float,
        previous_dpo: float | None,
        previous_upper: float | None,
        previous_lower: float | None,
        last_signal: int,
    ) -> int:
        """Return 1 or -1 only for a new, alternating strict band cross."""
        if previous_dpo is None or previous_upper is None or previous_lower is None:
            return 0
        crossed_up = dpo > upper and previous_dpo < previous_upper
        crossed_down = dpo < lower and previous_dpo > previous_lower
        if crossed_up and last_signal != 1:
            return 1
        if crossed_down and last_signal != -1:
            return -1
        return 0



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

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._prices.clear()
        self._dpo_values.clear()
        self._previous_dpo = None
        self._previous_upper = None
        self._previous_lower = None
        self._last_signal = 0
        self._exit_pending = False
        self._deferred_entry = None
