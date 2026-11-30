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


STRATEGY_SLUG = "multi-indicator-trend-following-strategy-with-dynamic-risk-management"


class _PineEma:
    """Incrementally reproduce Pine EMA seeding and updates."""

    def __init__(self, length: int) -> None:
        self.length = length
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.length:
                self.value = sum(self._seed) / self.length
            return self.value
        alpha = 2.0 / (self.length + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class _PineRsi:
    """Incrementally reproduce Wilder RSI with Pine-compatible RMA seeding."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.previous: float | None = None
        self._gains: list[float] = []
        self._losses: list[float] = []
        self.average_gain: float | None = None
        self.average_loss: float | None = None

    def update(self, close: float) -> float | None:
        if self.previous is None:
            self.previous = close
            return None
        change = close - self.previous
        self.previous = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self.average_gain is None or self.average_loss is None:
            self._gains.append(gain)
            self._losses.append(loss)
            if len(self._gains) < self.length:
                return None
            self.average_gain = sum(self._gains) / self.length
            self.average_loss = sum(self._losses) / self.length
        else:
            weight = float(self.length)
            self.average_gain = ((weight - 1.0) * self.average_gain + gain) / weight
            self.average_loss = ((weight - 1.0) * self.average_loss + loss) / weight
        if self.average_loss == 0.0:
            return 100.0
        if self.average_gain == 0.0:
            return 0.0
        return 100.0 - 100.0 / (1.0 + self.average_gain / self.average_loss)

    def reset(self) -> None:
        self.previous = None
        self._gains.clear()
        self._losses.clear()
        self.average_gain = None
        self.average_loss = None


def fmz_signal(
    close: float,
    previous_fast: float,
    previous_slow: float,
    fast: float,
    slow: float,
    ema_200: float,
    rsi: float,
    macd: float,
    macd_signal: float,
    lower_band: float,
    upper_band: float,
) -> str | None:
    """Return the PineScript entry direction for one completed bar."""
    crossed_up = fast > slow and previous_fast <= previous_slow
    crossed_down = fast < slow and previous_fast >= previous_slow
    if close > ema_200 and crossed_up and rsi > 50.0 and close > lower_band and macd > macd_signal:
        return "LONG"
    if close < ema_200 and crossed_down and rsi < 50.0 and close < upper_band and macd < macd_signal:
        return "SHORT"
    return None


def risk_levels(entry_price: float, side: str, stop_loss_pct: float, risk_reward_ratio: float) -> tuple[float, float]:
    """Return stop and take-profit prices for the open side."""
    risk = stop_loss_pct / 100.0
    if side == "LONG":
        return entry_price * (1.0 - risk), entry_price * (1.0 + risk * risk_reward_ratio)
    return entry_price * (1.0 + risk), entry_price * (1.0 - risk * risk_reward_ratio)


class MultiIndicatorTrendFollowingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ multi-indicator trend strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 20
    ema_slow_length: PositiveInt = 50
    rsi_length: PositiveInt = 14
    bb_length: PositiveInt = 20
    risk_reward_ratio: PositiveFloat = 1.5
    stop_loss_pct: PositiveFloat = 2.0
    warmup_days: PositiveInt = 17
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 2.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class MultiIndicatorTrendFollowingStrategy(Strategy):
    """Bar-based migration of FMZ strategy 481365.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``position_size_pct`` of 200% at leverage 2 with
    ``leverage`` 2 x ``order_fraction`` 1.0 of ``initial_capital``). A signal while in a
    position closes reduce-only first and opens only in ``on_position_closed`` once
    flat with nothing pending. The percent stop is measured from the actual average
    entry (also after a restart) and latches reduce-only closes until flat with nothing
    pending; a net position without a strategy position record is closed.
    """

    def __init__(self, config: MultiIndicatorTrendFollowingStrategyConfig) -> None:
        super().__init__(config)
        if config.ema_fast_length >= config.ema_slow_length:
            raise ValueError("Fast EMA length must be less than slow EMA length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.fast_ema = _PineEma(config.ema_fast_length)
        self.slow_ema = _PineEma(config.ema_slow_length)
        self.ema_200 = _PineEma(200)
        self.macd_fast = _PineEma(12)
        self.macd_slow = _PineEma(26)
        self.macd_signal = _PineEma(9)
        self.rsi = _PineRsi(config.rsi_length)
        self.bb_closes: deque[float] = deque(maxlen=config.bb_length)
        self.previous_fast: float | None = None
        self.previous_slow: float | None = None
        self.entry_price: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.bar_type and self.instrument is not None:
            self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, *, trade: bool) -> None:
        close = bar.close.as_double()
        previous_fast = self.fast_ema.value
        previous_slow = self.slow_ema.value
        fast = self.fast_ema.update(close)
        slow = self.slow_ema.update(close)
        ema_200 = self.ema_200.update(close)
        rsi = self.rsi.update(close)
        macd_fast = self.macd_fast.update(close)
        macd_slow = self.macd_slow.update(close)
        macd = None if macd_fast is None or macd_slow is None else macd_fast - macd_slow
        macd_signal = None if macd is None else self.macd_signal.update(macd)
        self.bb_closes.append(close)
        if not trade:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = take_hit = False
        if in_position:
            stop_hit, take_hit = self._risk_exit_state(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        elif take_hit:
            if not self._has_pending_orders():
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        ready = all(
            value is not None
            for value in (previous_fast, previous_slow, fast, slow, ema_200, rsi, macd, macd_signal)
        ) and len(self.bb_closes) == self.config.bb_length
        if not ready or self._has_pending_orders():
            return

        basis = sum(self.bb_closes) / len(self.bb_closes)
        deviation = sqrt(sum((value - basis) ** 2 for value in self.bb_closes) / len(self.bb_closes))
        action = fmz_signal(
            close,
            previous_fast,
            previous_slow,
            fast,
            slow,
            ema_200,
            rsi,
            macd,
            macd_signal,
            basis - 2.0 * deviation,
            basis + 2.0 * deviation,
        )
        side = {"LONG": OrderSide.BUY, "SHORT": OrderSide.SELL}.get(action)
        if side is None:
            return
        if in_position:
            # Source closes any open position before every entry: close first, open when flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        else:
            self._enter(side, close)

    def _enter(self, side: OrderSide, close: float) -> bool:
        quantity = self._qty(close)
        if quantity is None:
            return False
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)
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

    def _risk_exit_state(self, bar: Bar, *, is_long: bool) -> tuple[bool, bool]:
        """Return (stop_hit, take_hit) from the actual average entry of the open position."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True, False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True, False
        pct = float(self.config.stop_loss_pct)
        low = bar.low.as_double()
        high = bar.high.as_double()
        side = "LONG" if is_long else "SHORT"
        _, take = risk_levels(entry, side, pct, self.config.risk_reward_ratio)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct), high >= take
        return high * 100.0 >= entry * (100.0 + pct), low <= take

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
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_position_opened(self, event) -> None:
        self.entry_price = float(event.avg_px_open)

    def on_position_closed(self, event) -> None:
        self.entry_price = None
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._enter(side, price)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast_ema.reset()
        self.slow_ema.reset()
        self.ema_200.reset()
        self.macd_fast.reset()
        self.macd_slow.reset()
        self.macd_signal.reset()
        self.rsi.reset()
        self.bb_closes.clear()
        self.previous_fast = None
        self.previous_slow = None
        self.entry_price = None
        self._exit_pending = False
        self._deferred_entry = None
