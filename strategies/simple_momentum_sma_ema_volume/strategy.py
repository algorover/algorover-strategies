from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import NamedTuple

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

STRATEGY_SLUG = "simple-momentum-sma-ema-volume"


class _BarValues(NamedTuple):
    open: float
    low: float
    close: float
    volume: float


def _entry_signal(
    sma: float,
    ema: float,
    prior_bars: tuple[_BarValues, ...],
    volume_trigger: int,
) -> bool:
    """Evaluate the three source entry patterns using completed prior bars."""
    if sma <= ema or len(prior_bars) < 4:
        return False

    bar_4, bar_3, bar_2, bar_1 = prior_bars[-4:]
    three_bar_up = (
        bar_1.close >= bar_2.close
        and bar_3.close >= bar_4.close
        and bar_2.close >= bar_3.close
        and (
            bar_1.volume >= volume_trigger
            or bar_2.volume >= volume_trigger
            or bar_3.volume >= volume_trigger
        )
    )
    aggressive_three_bar = (
        bar_1.close > bar_3.close and bar_2.low >= bar_3.open
    )
    aggressive_four_bar = (
        bar_1.close > bar_4.close and bar_2.low >= bar_4.open
    )
    return three_bar_up or aggressive_three_bar or aggressive_four_bar


def _crossed_under(
    previous_sma: float,
    previous_ema: float,
    current_sma: float,
    current_ema: float,
) -> bool:
    """Return whether the SMA crossed from at-or-above to below the EMA."""
    return previous_sma >= previous_ema and current_sma < current_ema


class _MovingAverages:
    """Match Pine SMA and EMA initialization without compiled indicator introspection."""

    def __init__(self, sma_length: int, ema_length: int) -> None:
        self.sma_length = sma_length
        self.ema_length = ema_length
        self.closes: deque[float] = deque(maxlen=max(sma_length, ema_length))
        self.ema: float | None = None

    def update(self, close: float) -> tuple[float | None, float | None]:
        self.closes.append(close)
        sma = None
        if len(self.closes) >= self.sma_length:
            sma = sum(list(self.closes)[-self.sma_length :]) / self.sma_length

        if self.ema is None:
            if len(self.closes) >= self.ema_length:
                self.ema = sum(list(self.closes)[-self.ema_length :]) / self.ema_length
        else:
            alpha = 2.0 / (self.ema_length + 1.0)
            self.ema = alpha * close + (1.0 - alpha) * self.ema
        return sma, self.ema

    def reset(self) -> None:
        self.closes.clear()
        self.ema = None


class SimpleMomentumSmaEmaVolumeConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_length: PositiveInt = 10
    ema_length: PositiveInt = 20
    volume_trigger: int = 10
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.01860175
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.025


class SimpleMomentumSmaEmaVolume(Strategy):
    """Long-only SMA, EMA, price-pattern, and volume strategy from FMZ 434676.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; the former fixed 1 ETH entry maps to ``order_fraction``
    0.01860175 (median ETHUSDT daily close 1860.175 over the benchmark window on 100000
    initial capital at leverage 1). The added ``stop_loss_pct`` loss exit (not in the
    source) closes reduce-only when a completed bar's low breaches the percentage below the
    actual average entry price (rebuilt from the cache after a restart), then latches
    (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit and
    exit latch.
    """

    def __init__(self, config: SimpleMomentumSmaEmaVolumeConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self._averages = _MovingAverages(config.sma_length, config.ema_length)
        self._prior_bars: deque[_BarValues] = deque(maxlen=4)
        self._previous_sma: float | None = None
        self._previous_ema: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        previous_sma = self._previous_sma
        previous_ema = self._previous_ema
        current_sma, current_ema = self._averages.update(bar.close.as_double())

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        stop_hit = in_position and (not is_long or self._stop_hit(bar.low.as_double()))
        exiting = False
        if self._exit_pending or stop_hit:
            exiting = self._latch_exit(in_position)
            is_long = in_position = False

        if (
            not exiting
            and current_sma is not None
            and current_ema is not None
            and previous_sma is not None
            and previous_ema is not None
            and not self._has_pending_orders()
        ):
            if (
                is_long
                and _crossed_under(
                    previous_sma,
                    previous_ema,
                    current_sma,
                    current_ema,
                )
            ):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif (
                not in_position
                and _entry_signal(
                    current_sma,
                    current_ema,
                    tuple(self._prior_bars),
                    self.config.volume_trigger,
                )
            ):
                self._enter_long(bar.close.as_double())

        if current_sma is not None and current_ema is not None:
            self._previous_sma = current_sma
            self._previous_ema = current_ema
        self._prior_bars.append(self._bar_values(bar))

    def _update_state(self, bar: Bar) -> None:
        sma, ema = self._averages.update(bar.close.as_double())
        if sma is not None and ema is not None:
            self._previous_sma = sma
            self._previous_ema = ema
        self._prior_bars.append(self._bar_values(bar))

    @staticmethod
    def _bar_values(bar: Bar) -> _BarValues:
        return _BarValues(
            open=bar.open.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            volume=bar.volume.as_double(),
        )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _has_pending(self) -> bool:
        return self._has_pending_orders()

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

    def _stop_hit(self, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._averages.reset()
        self._prior_bars.clear()
        self._previous_sma = None
        self._previous_ema = None
