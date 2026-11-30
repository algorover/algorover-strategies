from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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


STRATEGY_SLUG = "rsi-macd-volume-adaptive"


class RsiMacdVolumeAdaptiveConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    ma_type: str = "SMA"
    ma_length: PositiveInt = 14
    bb_multiplier: PositiveFloat = 2.0
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00075065
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0009


@dataclass(frozen=True)
class _Signals:
    enter_long: bool
    exit_long: bool
    bullish_engulfing: bool
    macd_cross_up: bool
    macd_cross_down: bool
    rsi: float
    delta_volume: float


class _Ema:
    def __init__(self, length: int) -> None:
        self.alpha = 2.0 / (length + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        if self.value is None:
            self.value = value
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value


class _Rma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) < self.length:
                return None
            self.value = sum(self.seed) / self.length
            self.seed.clear()
        else:
            self.value = (self.value * (self.length - 1) + value) / self.length
        return self.value


class _Sma:
    def __init__(self, length: int) -> None:
        self.values: deque[float] = deque(maxlen=length)
        self.length = length

    def update(self, value: float) -> float | None:
        self.values.append(value)
        if len(self.values) < self.length:
            return None
        return sum(self.values) / self.length


class _SignalState:
    """Replicate the Pine bar-close signal calculations without engine state."""

    def __init__(self, config: RsiMacdVolumeAdaptiveConfig) -> None:
        self.rsi_up = _Rma(int(config.rsi_length))
        self.rsi_down = _Rma(int(config.rsi_length))
        self.fast_ema = _Ema(int(config.macd_fast))
        self.slow_ema = _Ema(int(config.macd_slow))
        self.signal_sma = _Sma(int(config.macd_signal))
        self.previous_close: float | None = None
        self.previous_open: float | None = None
        self.previous_macd: float | None = None
        self.previous_signal: float | None = None
        self.up_volume = 0.0
        self.down_volume = 0.0

    def update(
        self,
        *,
        open_: float,
        close: float,
        volume: float,
    ) -> _Signals | None:
        if close > open_:
            self.up_volume += volume
        elif close < open_:
            self.down_volume += volume
        delta_volume = self.up_volume - self.down_volume

        fast = self.fast_ema.update(close)
        slow = self.slow_ema.update(close)
        macd = fast - slow
        signal = self.signal_sma.update(macd)

        bullish_engulfing = False
        rsi: float | None = None
        if self.previous_close is not None and self.previous_open is not None:
            change = close - self.previous_close
            average_up = self.rsi_up.update(max(change, 0.0))
            average_down = self.rsi_down.update(max(-change, 0.0))
            bullish_engulfing = (
                self.previous_open > self.previous_close
                and close > open_
                and close >= self.previous_open
                and self.previous_close >= open_
                and close - open_ > self.previous_open - self.previous_close
            )
            if average_up is not None and average_down is not None:
                if average_down == 0.0:
                    rsi = 100.0
                elif average_up == 0.0:
                    rsi = 0.0
                else:
                    rsi = 100.0 - 100.0 / (1.0 + average_up / average_down)

        cross_up = False
        cross_down = False
        if (
            signal is not None
            and self.previous_macd is not None
            and self.previous_signal is not None
        ):
            cross_up = macd > signal and self.previous_macd <= self.previous_signal
            cross_down = macd < signal and self.previous_macd >= self.previous_signal

        self.previous_open = open_
        self.previous_close = close
        self.previous_macd = macd
        if signal is not None:
            self.previous_signal = signal

        if rsi is None or signal is None:
            return None
        enter_long = (cross_up or bullish_engulfing) and rsi < 70.0 and delta_volume > 0.0
        exit_long = cross_down or rsi > 60.0
        return _Signals(
            enter_long=enter_long,
            exit_long=exit_long,
            bullish_engulfing=bullish_engulfing,
            macd_cross_up=cross_up,
            macd_cross_down=cross_down,
            rsi=rsi,
            delta_volume=delta_volume,
        )


class RsiMacdVolumeAdaptive(Strategy):
    """Long-only RSI, MACD, engulfing, and cumulative-volume strategy.

    This ports FMZ strategy 474952 on one-hour close bars. Entries require a
    MACD bullish crossover or bullish engulfing pattern, RSI below 70, and
    positive cumulative directional volume. A MACD bearish crossover or RSI
    above 60 closes the long position. The source has no stop-loss or take-profit.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing (the legacy fixed 1 SOL maps to
    ``order_fraction``) and exposure gate; added a ``stop_loss_pct`` percent stop from the actual
    average entry on completed bars with an exit latch (not in the source); reduce-only exits.
    """

    _MA_TYPES = {"SMA", "Bollinger Bands", "EMA", "SMMA (RMA)", "WMA", "VWMA"}

    def __init__(self, config: RsiMacdVolumeAdaptiveConfig) -> None:
        super().__init__(config)
        if config.ma_type not in self._MA_TYPES:
            raise ValueError(f"Unsupported ma_type: {config.ma_type}")
        if int(config.macd_fast) >= int(config.macd_slow):
            raise ValueError("macd_fast must be less than macd_slow")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_equivalent_leverage is None or config.max_equivalent_leverage <= 0.0:
            raise ValueError("max_equivalent_leverage must be positive")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self.signal_bar_type = config.bar_type
        self._signals = _SignalState(config)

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
        if self._risk_exit(bar):
            return
        if signals is None or self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if signals.enter_long and not is_long:
            self._enter_long(bar.close.as_double())
        if signals.exit_long and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance(self, bar: Bar, *, trade: bool) -> _Signals | None:
        signals = self._signals.update(
            open_=bar.open.as_double(),
            close=bar.close.as_double(),
            volume=bar.volume.as_double(),
        )
        return signals if trade else None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter_long(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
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

    def _risk_exit(self, bar: Bar) -> bool:
        """Run the percent stop and exit latch; True while the exit is still in progress."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            return self._latch_exit(in_position)
        return False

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, checked on a completed bar."""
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._signals = _SignalState(self.config)
