from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema200-stochastic-rsi"


class Ema200StochasticRsiConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the numeric defaults from the FMZ source."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_period: PositiveInt = 200
    rsi_period: PositiveInt = 14
    stoch_period: PositiveInt = 14
    smooth_k: PositiveInt = 3
    smooth_d: PositiveInt = 3
    oversold_level: PositiveFloat = 20.0
    overbought_level: PositiveFloat = 80.0
    atr_multiple: PositiveFloat = 2.0
    reward_risk_ratio: PositiveFloat = 1.5
    shadow_ratio_pct: PositiveFloat = 20.0
    key_candle_change_pct: PositiveFloat = 0.5
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 14
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    # Legacy fixed 100 USDT per order on the 100000 USDT starting balance at 1x.
    order_fraction: PositiveFloat = 0.001
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0012


class Ema200StochasticRsi(Strategy):
    """EMA trend filter with candle-confirmed Stochastic RSI reversals.

    The source computes ATR bands and declares a reward-risk input, but neither
    value participates in an entry or exit order. They remain configuration
    fields for source-default parity and intentionally do not add exits.
    Opposite signals reverse the current net position, matching Pine
    ``strategy.entry`` behavior with pyramiding set to one.

    V3: every opening order is sized by the shared managed capital-fraction decision
    with the Runtime exposure snapshot; the legacy fixed ``order_cash`` of 100 USDT maps
    to ``order_fraction`` 0.001 of the 100000 USDT preset capital at 1x. A reversal
    closes the open position reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. The
    migration-added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only
    when a completed bar breaches the percentage from the actual average fill, then
    latches (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open
    reversal, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: Ema200StochasticRsiConfig) -> None:
        super().__init__(config)
        if config.shadow_ratio_pct > 100.0:
            raise ValueError("shadow_ratio_pct must be <= 100")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._ema: float | None = None
        self._previous_close: float | None = None
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        rsi_history_size = config.stoch_period + config.smooth_k + config.smooth_d + 2
        self._rsi_values: deque[float] = deque(maxlen=rsi_history_size)
        self._raw_stoch_values: deque[float] = deque(maxlen=config.smooth_k)
        self._k_values: deque[float] = deque(maxlen=config.smooth_d + 1)
        self._previous_bar: tuple[float, float, float, float] | None = None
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
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, trade: bool) -> None:
        current = (
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        previous_k = self._k_values[-1] if self._k_values else None
        previous_d = self._current_d()
        self._update_indicators(current[3])
        current_k = self._k_values[-1] if self._k_values else None
        current_d = self._current_d()

        direction = 0
        if (
            trade
            and self._previous_bar is not None
            and self._ema is not None
            and previous_k is not None
            and previous_d is not None
            and current_k is not None
            and current_d is not None
        ):
            direction = self._signal_direction(
                current=current,
                previous=self._previous_bar,
                ema=self._ema,
                previous_k=previous_k,
                previous_d=previous_d,
                current_k=current_k,
                current_d=current_d,
            )
        self._previous_bar = current
        if not trade:
            return

        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        in_position = self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(
            instrument_id,
        )
        if self._exit_pending or (in_position and self._stop_hit(current[1], current[2])):
            if self._latch_exit(in_position):
                return

        if direction != 0 and not self._has_pending():
            self._apply_signal(direction, current[3])

    def _update_indicators(self, close: float) -> None:
        alpha = 2.0 / (self.config.ema_period + 1.0)
        self._ema = close if self._ema is None else alpha * close + (1.0 - alpha) * self._ema

        if self._previous_close is None:
            self._previous_close = close
            return
        change = close - self._previous_close
        self._previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._average_gain is None or self._average_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self.config.rsi_period:
                return
            self._average_gain = sum(self._seed_gains) / self.config.rsi_period
            self._average_loss = sum(self._seed_losses) / self.config.rsi_period
        else:
            period = self.config.rsi_period
            self._average_gain = (self._average_gain * (period - 1) + gain) / period
            self._average_loss = (self._average_loss * (period - 1) + loss) / period

        if self._average_loss == 0.0:
            rsi = 100.0 if self._average_gain > 0.0 else 50.0
        else:
            rsi = 100.0 - 100.0 / (1.0 + self._average_gain / self._average_loss)
        self._rsi_values.append(rsi)
        if len(self._rsi_values) < self.config.stoch_period:
            return
        window = list(self._rsi_values)[-self.config.stoch_period :]
        lowest, highest = min(window), max(window)
        raw_stoch = 0.0 if highest == lowest else 100.0 * (window[-1] - lowest) / (highest - lowest)
        self._raw_stoch_values.append(raw_stoch)
        if len(self._raw_stoch_values) == self.config.smooth_k:
            self._k_values.append(sum(self._raw_stoch_values) / self.config.smooth_k)

    def _current_d(self) -> float | None:
        if len(self._k_values) < self.config.smooth_d:
            return None
        values = list(self._k_values)[-self.config.smooth_d :]
        return sum(values) / self.config.smooth_d

    def _signal_direction(
        self,
        *,
        current: tuple[float, float, float, float],
        previous: tuple[float, float, float, float],
        ema: float,
        previous_k: float,
        previous_d: float,
        current_k: float,
        current_d: float,
    ) -> int:
        """Return 1 for long, -1 for short, or 0 when no signal is present."""
        open_price, high, low, close = current
        previous_open, previous_high, previous_low, previous_close = previous
        candle_range = high - low
        if candle_range <= 0.0 or open_price <= 0.0 or high == close:
            return 0
        shadow_limit = self.config.shadow_ratio_pct / 100.0
        change_limit = self.config.key_candle_change_pct / 100.0
        cross_up = previous_k <= previous_d and current_k > current_d
        cross_down = previous_k >= previous_d and current_k < current_d
        long_signal = (
            close > ema
            and current_k < self.config.oversold_level
            and current_d < self.config.oversold_level
            and cross_up
            and high > previous_high
            and previous_close > previous_open
            and close > open_price
            and (high - close) / candle_range <= shadow_limit
            and close / open_price - 1.0 >= change_limit
        )
        if long_signal:
            return 1
        short_signal = (
            close < ema
            and current_k > self.config.overbought_level
            and current_d > self.config.overbought_level
            and cross_down
            and low < previous_low
            and previous_close < previous_open
            and close < open_price
            and abs(high - open_price) / abs(high - close) <= shadow_limit
            and 1.0 - close / open_price >= change_limit
        )
        return -1 if short_signal else 0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _apply_signal(self, direction: int, price: float) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (direction > 0 and is_long) or (direction < 0 and is_short):
            return
        side = OrderSide.BUY if direction > 0 else OrderSide.SELL
        if is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if self._exit_pending and self._is_flat() and not self._has_pending():
            self._exit_pending = False
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        )

    def _stop_hit(self, high: float, low: float) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        positions = self._open_positions()
        if not positions:
            # Net position without a strategy position record: exit rather than hold it.
            return True
        pct = float(self.config.stop_loss_pct)
        for position in positions:
            average = float(position.avg_px_open)
            if average <= 0.0:
                return True
            if position.is_long and low * 100.0 <= average * (100.0 - pct):
                return True
            if position.is_short and high * 100.0 >= average * (100.0 + pct):
                return True
        return False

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

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self._open_positions()

    def _quantity(self, price: float):
        """Size one opening order from the Runtime snapshot (never assumes flat/zero)."""
        assert self.instrument is not None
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._ema = None
        self._previous_close = None
        self._average_gain = None
        self._average_loss = None
        self._seed_gains.clear()
        self._seed_losses.clear()
        self._rsi_values.clear()
        self._raw_stoch_values.clear()
        self._k_values.clear()
        self._previous_bar = None
        self._exit_pending = False
        self._deferred_entry = None
