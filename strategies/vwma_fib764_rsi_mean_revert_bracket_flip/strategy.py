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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "vwma-fib764-rsi-mean-revert-bracket-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _pine_stdev(values: list[float]) -> float:
    mean = sum(values) / len(values)
    var = sum((x - mean) ** 2 for x in values) / len(values)
    return var**0.5


class _VolumeWeightedMovingAverage:
    """Rolling volume-weighted moving average matching Pine ``ta.vwma``."""

    def __init__(self, length: int) -> None:
        self.length = length
        self._samples: deque[tuple[float, float]] = deque(maxlen=length)
        self._weighted_sum = 0.0
        self._volume_sum = 0.0

    @property
    def initialized(self) -> bool:
        return len(self._samples) == self.length

    @property
    def value(self) -> float:
        if self._volume_sum == 0.0:
            return float("nan")
        return self._weighted_sum / self._volume_sum

    def update(self, price: float, volume: float) -> None:
        if len(self._samples) == self.length:
            old_price, old_volume = self._samples[0]
            self._weighted_sum -= old_price * old_volume
            self._volume_sum -= old_volume
        self._samples.append((price, volume))
        self._weighted_sum += price * volume
        self._volume_sum += volume

    def reset(self) -> None:
        self._samples.clear()
        self._weighted_sum = 0.0
        self._volume_sum = 0.0


class VwmaFib764RsiMeanRevertBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    vwma_length: PositiveInt = 200
    deviation_mult: PositiveFloat = 3.0
    fib_level: PositiveInt = 764
    rsi_length: PositiveInt = 14
    rsi_oversold: float = 0.30
    rsi_overbought: float = 0.70
    stop_loss_pct: PositiveFloat = 0.2
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class VwmaFib764RsiMeanRevertBracketFlip(Strategy):
    """VWMA Fibonacci stdev bands with lagged RSI crossover mean-reversion entries.

    FMZ index 5793 (Fibonacci-Golden-Ratio-and-Relative-Strength-RSI-Strategy.md).
    ``basis = vwma(hlc3, 200)``; bands at ``±dev`` and ``±0.764*dev`` (level 764).
    Long when ``low < fd1`` and ``crossover(rsi[1], 30)`` with ``high < fd764``;
    short when ``high > fu1`` and ``crossunder(rsi[1], 70)`` with ``low > fu764``.
    Exits at opposite 0.764 band with 0.2% stop. Source ``period: 1m`` →
    ``1-MINUTE-LAST-EXTERNAL``. Pine RSI 0–100 mapped to Nautilus 0–1 scale.

    Managed runtime contract: entries (only from flat) go through the shared
    capital-fraction decision with the Runtime exposure snapshot (``_qty``); the legacy
    percent-of-balance ``notional_fraction`` maps to ``leverage × order_fraction`` of
    ``initial_capital``. The band target and the percent stop cancel open orders and
    close reduce-only, latched until actually flat with no pending orders. After a
    restart the stop is rebuilt from the actual average fill (``avg_px_open``) and the
    target from the current 0.764 band; a net position without a strategy position
    record is closed through the latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, exit latch and
    restart-safe stop/target rebuild.
    """

    def __init__(self, config: VwmaFib764RsiMeanRevertBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.01 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.01 and below 100")
        length = int(config.vwma_length)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._hlc3: deque[float] = deque(maxlen=length)
        self._volumes: deque[float] = deque(maxlen=length)
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._rsi_history: deque[float] = deque(maxlen=3)
        self._exit_target = 0.0
        self._entry_price = 0.0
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short

        rebuild_target = False
        exit_now = False
        if in_position and not self._exit_pending:
            if self._entry_price <= 0.0:
                # Restart: rebuild the stop anchor from the actual average fill.
                average = self._average_entry()
                if average is None:
                    exit_now = True
                else:
                    self._entry_price = average
                    self._exit_target = 0.0
                    rebuild_target = True
            if not exit_now:
                exit_now = self._exit_hit(high, low, is_long=is_long)
        latched = False
        if self._exit_pending or exit_now:
            self._entry_price = 0.0
            self._exit_target = 0.0
            latched = self._latch_exit(in_position)
            is_long = is_short = False

        long_entry, short_entry, fd764, fu764 = self._advance(bar, trade=True)
        if rebuild_target and not latched and self._bands() is not None:
            self._exit_target = fd764 if is_long else fu764
        if latched or self._has_pending():
            return
        if not self._bands():
            return
        if long_entry and not is_long and not is_short:
            if self._enter(OrderSide.BUY, close):
                self._entry_price = close
                self._exit_target = fd764
        elif short_entry and not is_short and not is_long:
            if self._enter(OrderSide.SELL, close):
                self._entry_price = close
                self._exit_target = fu764

    def _exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Return whether the bar reached the band target or the percent stop."""
        entry = self._entry_price
        pct = float(self.config.stop_loss_pct)
        target = self._exit_target
        if is_long:
            return (target > 0.0 and high >= target) or low * 100.0 <= entry * (100.0 - pct)
        return (target > 0.0 and low <= target) or high * 100.0 >= entry * (100.0 + pct)

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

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

    def _bands(self) -> tuple[float, float, float, float, float] | None:
        length = int(self.config.vwma_length)
        if len(self._hlc3) < length or len(self._volumes) < length:
            return None
        hlc3 = list(self._hlc3)
        volumes = list(self._volumes)
        vol_sum = sum(volumes)
        if vol_sum <= 0.0:
            return None
        basis = sum(p * v for p, v in zip(hlc3, volumes)) / vol_sum
        dev = float(self.config.deviation_mult) * _pine_stdev(hlc3)
        fib_ratio = 0.001 * float(self.config.fib_level)
        fu764 = basis + fib_ratio * dev
        fu1 = basis + dev
        fd764 = basis - fib_ratio * dev
        fd1 = basis - dev
        return basis, fu764, fu1, fd764, fd1

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, float, float]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        hlc3 = (high + low + close) / 3.0
        self._hlc3.append(hlc3)
        self._volumes.append(volume)
        self._rsi.update_raw(close)
        rsi_val = float(self._rsi.value) if self._rsi.initialized else None
        if rsi_val is not None:
            self._rsi_history.append(rsi_val)
        levels = self._bands()
        if levels is None or len(self._rsi_history) < 3:
            return False, False, 0.0, 0.0
        _, fu764, fu1, fd764, fd1 = levels
        long_entry = short_entry = False
        if trade:
            rsi_lag2 = self._rsi_history[-3]
            rsi_lag1 = self._rsi_history[-2]
            oversold = float(self.config.rsi_oversold)
            overbought = float(self.config.rsi_overbought)
            rsi_cross_up = _crossed_over(rsi_lag2, oversold, rsi_lag1, oversold)
            rsi_cross_down = _crossed_under(rsi_lag2, overbought, rsi_lag1, overbought)
            long_entry = low < fd1 and rsi_cross_up and high < fd764
            short_entry = high > fu1 and rsi_cross_down and low > fu764
        return long_entry, short_entry, fd764, fu764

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
        self._hlc3.clear()
        self._volumes.clear()
        self._rsi.reset()
        self._rsi_history.clear()
        self._exit_target = 0.0
        self._entry_price = 0.0
        self._exit_pending = False
