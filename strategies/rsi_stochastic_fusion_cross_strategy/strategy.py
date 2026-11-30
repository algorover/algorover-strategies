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


STRATEGY_SLUG = "rsi-stochastic-fusion-cross-strategy"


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


class RsiStochasticFusionCrossStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration matching the representable FMZ source defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    rsi_buy_line: float = 37.0
    rsi_sell_line: float = 49.0
    rsi_ma_length: PositiveInt = 14
    rsi_ma_buy_line: float = 40.0
    rsi_ma_sell_line: float = 60.0
    stochastic_k_length: PositiveInt = 14
    stochastic_k_smoothing: PositiveInt = 3
    stochastic_d_smoothing: PositiveInt = 3
    stochastic_buy_line: float = 20.0
    stochastic_sell_line: float = 80.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.001
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0012


class RsiStochasticFusionCrossStrategy(Strategy):
    """Trade synchronized RSI, RSI-SMA, and Stochastic crossovers.

    Indicators use completed two-hour bars. The RSI source is OHLC4, while the
    Stochastic source uses close against the rolling high-low range. Opposite
    signals reverse the net position, matching Pine ``strategy.entry`` with
    default pyramiding. The source defines no separate stop or take-profit.

    Changelog 2026-09-26: Strategy Refactor V3. The former fixed 100 USDT ``order_cash``
    is a managed ``order_fraction`` of ``initial_capital x leverage`` sized through the
    shared capital-fraction decision with the Runtime exposure snapshot. An opposite
    signal first closes the open position reduce-only and opens the new side only from
    ``on_position_closed`` once flat with nothing pending. Added ``stop_loss_pct`` loss
    exit from the actual average fill on completed bars; it (or a position without an
    average entry, e.g. after a restart) cancels open orders and latches reduce-only
    closes until flat, with no entry on that path.
    """

    def __init__(self, config: RsiStochasticFusionCrossStrategyConfig) -> None:
        super().__init__(config)
        self._validate_levels(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[int, float] | None = None
        self.instrument: Instrument | None = None
        self._previous_rsi_source: float | None = None
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        self._rsi_values: deque[float] = deque(maxlen=config.rsi_ma_length)
        self._highs: deque[float] = deque(maxlen=config.stochastic_k_length)
        self._lows: deque[float] = deque(maxlen=config.stochastic_k_length)
        self._raw_stochastic: deque[float] = deque(maxlen=config.stochastic_k_smoothing)
        self._stochastic_k: deque[float] = deque(maxlen=config.stochastic_d_smoothing)

    @staticmethod
    def _validate_levels(config: RsiStochasticFusionCrossStrategyConfig) -> None:
        levels = (
            config.rsi_buy_line,
            config.rsi_sell_line,
            config.rsi_ma_buy_line,
            config.rsi_ma_sell_line,
            config.stochastic_buy_line,
            config.stochastic_sell_line,
        )
        if any(level < 0.0 or level > 100.0 for level in levels):
            raise ValueError("Indicator levels must be between 0 and 100")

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
        previous = self._indicator_snapshot()
        ohlc4 = (
            bar.open.as_double()
            + bar.high.as_double()
            + bar.low.as_double()
            + bar.close.as_double()
        ) / 4.0
        self._update_rsi(ohlc4)
        self._update_stochastic(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )
        current = self._indicator_snapshot()
        if trade:
            # A deferred flip entry belongs to the bar that produced it only.
            self._deferred_entry = None
            side = self._current_side()
            if self._exit_pending or (side != 0 and self._stop_required(side, bar)):
                if self._latch_exit(side != 0):
                    return
        direction = 0
        if trade and previous is not None and current is not None:
            direction = self._signal_direction(previous=previous, current=current)
        if direction != 0 and not self._has_pending():
            self._submit_target(direction, bar.close.as_double())

    def _update_rsi(self, source: float) -> None:
        if self._previous_rsi_source is None:
            self._previous_rsi_source = source
            return
        change = source - self._previous_rsi_source
        self._previous_rsi_source = source
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._average_gain is None or self._average_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self.config.rsi_length:
                return
            self._average_gain = sum(self._seed_gains) / self.config.rsi_length
            self._average_loss = sum(self._seed_losses) / self.config.rsi_length
        else:
            period = self.config.rsi_length
            self._average_gain = (self._average_gain * (period - 1) + gain) / period
            self._average_loss = (self._average_loss * (period - 1) + loss) / period

        if self._average_loss == 0.0:
            rsi = 100.0 if self._average_gain > 0.0 else 50.0
        else:
            relative_strength = self._average_gain / self._average_loss
            rsi = 100.0 - 100.0 / (1.0 + relative_strength)
        self._rsi_values.append(rsi)

    def _update_stochastic(self, *, high: float, low: float, close: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self.config.stochastic_k_length:
            return
        lowest = min(self._lows)
        highest = max(self._highs)
        raw = 0.0 if highest == lowest else 100.0 * (close - lowest) / (highest - lowest)
        self._raw_stochastic.append(raw)
        if len(self._raw_stochastic) == self.config.stochastic_k_smoothing:
            self._stochastic_k.append(
                sum(self._raw_stochastic) / self.config.stochastic_k_smoothing,
            )

    def _indicator_snapshot(self) -> tuple[float, float, float, float] | None:
        """Return RSI, smoothed RSI, Stochastic K, and Stochastic D when ready."""
        if (
            len(self._rsi_values) < self.config.rsi_ma_length
            or not self._stochastic_k
            or len(self._stochastic_k) < self.config.stochastic_d_smoothing
        ):
            return None
        smoothed_rsi = sum(self._rsi_values) / self.config.rsi_ma_length
        stochastic_d = sum(self._stochastic_k) / self.config.stochastic_d_smoothing
        return self._rsi_values[-1], smoothed_rsi, self._stochastic_k[-1], stochastic_d

    def _signal_direction(
        self,
        *,
        previous: tuple[float, float, float, float],
        current: tuple[float, float, float, float],
    ) -> int:
        """Return 1 for a long signal, -1 for a short signal, or 0 otherwise."""
        previous_rsi, previous_rsi_ma, previous_k, previous_d = previous
        rsi, rsi_ma, stochastic_k, stochastic_d = current
        bullish_stochastic_cross = previous_k <= previous_d and stochastic_k > stochastic_d
        bearish_stochastic_cross = previous_k >= previous_d and stochastic_k < stochastic_d
        bullish_rsi_cross = previous_rsi <= previous_rsi_ma and rsi > rsi_ma
        bearish_rsi_cross = previous_rsi >= previous_rsi_ma and rsi < rsi_ma
        long_signal = (
            rsi > previous_rsi
            and rsi < self.config.rsi_buy_line
            and bullish_stochastic_cross
            and stochastic_k < self.config.stochastic_buy_line
            and bullish_rsi_cross
            and rsi < self.config.rsi_ma_buy_line
        )
        if long_signal:
            return 1
        short_signal = (
            rsi < previous_rsi
            and rsi > self.config.rsi_sell_line
            and bearish_stochastic_cross
            and stochastic_k > self.config.stochastic_sell_line
            and bearish_rsi_cross
            and rsi > self.config.rsi_ma_sell_line
        )
        return -1 if short_signal else 0

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _submit_target(self, target: int, price: float) -> None:
        """Move to a net target without pyramiding.

        An opposite position is closed reduce-only first; the new side opens only from
        ``on_position_closed`` once actually flat with no pending orders.
        """
        current_side = self._current_side()
        if target == current_side:
            return
        if current_side != 0:
            self._deferred_entry = (target, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._deferred_entry is not None or self._has_pending():
            return
        self._open(target, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        target, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or self._current_side() != 0 or self._has_pending():
            return
        self._open(target, price)

    def _open(self, target: int, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
                quantity=quantity,
            ),
        )

    def _stop_required(self, side: int, bar: Bar) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return stop_loss_hit(
            side, avg, bar.high.as_double(), bar.low.as_double(), float(self.config.stop_loss_pct),
        )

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _quantity(self, price: float):
        """Size one opening order from the Runtime snapshot; never assume flat exposure."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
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
        self._previous_rsi_source = None
        self._average_gain = None
        self._average_loss = None
        self._seed_gains.clear()
        self._seed_losses.clear()
        self._rsi_values.clear()
        self._highs.clear()
        self._lows.clear()
        self._raw_stochastic.clear()
        self._stochastic_k.clear()
        self._exit_pending = False
        self._deferred_entry = None
