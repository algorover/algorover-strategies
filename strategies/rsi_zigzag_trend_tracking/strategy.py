from __future__ import annotations

from datetime import timedelta
from math import isnan

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-zigzag-trend-tracking"


class RsiZigzagTrendTrackingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 5
    oversold: PositiveFloat = 25.0
    overbought: PositiveFloat = 75.0
    zigzag_percent: PositiveFloat = 1.0
    enable_long: bool = True
    enable_short: bool = False
    warmup_days: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.000611
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00074


class _WilderRsi:
    """Incremental RSI with Pine's Wilder moving-average initialization."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.previous_close: float | None = None
        self.gains: list[float] = []
        self.losses: list[float] = []
        self.average_gain: float | None = None
        self.average_loss: float | None = None

    def update(self, close: float) -> float | None:
        if self.previous_close is None:
            self.previous_close = close
            return None

        change = close - self.previous_close
        self.previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)

        if self.average_gain is None or self.average_loss is None:
            self.gains.append(gain)
            self.losses.append(loss)
            if len(self.gains) < self.length:
                return None
            self.average_gain = sum(self.gains) / self.length
            self.average_loss = sum(self.losses) / self.length
        else:
            weight = self.length - 1
            self.average_gain = (self.average_gain * weight + gain) / self.length
            self.average_loss = (self.average_loss * weight + loss) / self.length

        if self.average_loss == 0.0:
            return 100.0
        if self.average_gain == 0.0:
            return 0.0
        relative_strength = self.average_gain / self.average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)

    def reset(self) -> None:
        self.previous_close = None
        self.gains.clear()
        self.losses.clear()
        self.average_gain = None
        self.average_loss = None


class _RsiZigzagSignal:
    """Reproduce the source's RSI trigger-price ZigZag state machine."""

    def __init__(self, length: int, oversold: float, overbought: float, percent: float) -> None:
        self.rsi = _WilderRsi(length)
        self.oversold = oversold
        self.overbought = overbought
        self.fraction = percent * 0.01
        self.previous_rsi: float | None = None
        self.last_open_long = float("nan")
        self.last_open_short = float("nan")
        self.trend = 1
        self.low_level = float("nan")
        self.high_level = float("nan")

    def update(self, close: float) -> tuple[bool, bool]:
        rsi = self.rsi.update(close)
        if rsi is None:
            return False, False
        return self.update_from_rsi(rsi, close)

    def update_from_rsi(self, rsi: float, close: float) -> tuple[bool, bool]:
        crossed_oversold = (
            self.previous_rsi is not None
            and rsi > self.oversold
            and self.previous_rsi <= self.oversold
        )
        crossed_overbought = (
            self.previous_rsi is not None
            and rsi < self.overbought
            and self.previous_rsi >= self.overbought
        )
        self.previous_rsi = rsi

        if crossed_oversold:
            self.last_open_long = close
        if crossed_overbought:
            self.last_open_short = close

        if isnan(self.low_level):
            self.low_level = self.last_open_short
        if isnan(self.high_level):
            self.high_level = self.last_open_long

        previous_trend = self.trend
        if self.trend > 0:
            if self.last_open_long >= self.high_level:
                self.high_level = self.last_open_long
            elif self.last_open_short < self.high_level * (1.0 - self.fraction):
                self.trend = -1
                self.low_level = self.last_open_short
        else:
            if self.last_open_short <= self.low_level:
                self.low_level = self.last_open_short
            elif self.last_open_long > self.low_level * (1.0 + self.fraction):
                self.trend = 1
                # The source intentionally assigns the short trigger to HH here.
                self.high_level = self.last_open_short

        return previous_trend < 0 < self.trend, previous_trend > 0 > self.trend

    def reset(self) -> None:
        self.rsi.reset()
        self.previous_rsi = None
        self.last_open_long = float("nan")
        self.last_open_short = float("nan")
        self.trend = 1
        self.low_level = float("nan")
        self.high_level = float("nan")


class RsiZigzagTrendTracking(Strategy):
    """FMZ 442536 RSI-triggered ZigZag trend tracking on 15-minute bars.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing replaces the hard-coded
    one-unit order; an opposite transition that the port filled with a one-unit
    offsetting order now closes the position reduce-only; an added ``stop_loss_pct`` from
    the average fill latches reduce-only closes until flat.
    """

    def __init__(self, config: RsiZigzagTrendTrackingConfig) -> None:
        super().__init__(config)
        if config.oversold >= config.overbought:
            raise ValueError("oversold must be less than overbought")
        if config.overbought > 100.0:
            raise ValueError("overbought must be <= 100")
        if config.zigzag_percent > 100.0:
            raise ValueError("zigzag_percent must be <= 100")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signal = _RsiZigzagSignal(
            int(config.rsi_length),
            float(config.oversold),
            float(config.overbought),
            float(config.zigzag_percent),
        )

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
        transition = self._advance(bar, trade=True)
        side = self._side()
        # Risk exit runs before signal and pending-order checks.
        if self._exit_pending or self._stop_hit(bar, side):
            self._latch_exit(side)
            return
        if transition is None or self._has_pending():
            return
        long_transition, short_transition = transition
        close = bar.close.as_double()

        if short_transition:
            if self.config.enable_short:
                if side > 0:
                    # The port's one-unit sell only offset the one-unit long: close it.
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                elif side == 0:
                    self._enter(OrderSide.SELL, close)
            elif self.config.enable_long and side > 0:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if long_transition:
            if self.config.enable_long and self.config.enable_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif self.config.enable_long and side < 0:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif self.config.enable_long and side == 0:
                self._enter(OrderSide.BUY, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        transition = self._signal.update(bar.close.as_double())
        if not trade:
            return None
        return transition

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _stop_hit(self, bar: Bar, side: int) -> bool:
        """Percent stop from the actual average fill; also covers a restarted position."""
        if side == 0:
            return False
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # A net position without a strategy position record is closed, never held.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if side > 0:
            return bar.low.as_double() * 100.0 <= entry * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= entry * (100.0 + pct)

    def _latch_exit(self, side: int) -> None:
        """Cancel orders and keep closing until actually flat with nothing pending."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                reduce_only=False,
            ),
        )

    def _quantity(self, price: float):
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
        self._signal.reset()
        self._exit_pending = False
