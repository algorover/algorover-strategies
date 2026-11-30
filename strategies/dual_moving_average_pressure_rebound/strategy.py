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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import OrderType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-moving-average-pressure-rebound"


def entry_signal(
    close: float,
    long_sma: float | None,
    short_sma: float | None,
    rsi: float | None,
    *,
    rsi_threshold: float,
    is_flat: bool,
) -> bool:
    """Return the source entry condition without changing its long-only direction."""
    return bool(
        is_flat
        and long_sma is not None
        and short_sma is not None
        and rsi is not None
        and close > long_sma
        and close < short_sma
        and rsi < rsi_threshold
    )


def rebound_exit_signal(
    close: float,
    short_sma: float | None,
    previous_low: float | None,
    *,
    is_long: bool,
) -> bool:
    """Return the source close condition using the prior bar low."""
    return bool(
        is_long
        and short_sma is not None
        and previous_low is not None
        and close > short_sma
        and close < previous_low
    )


class _RollingSma:
    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)
        self.total = 0.0

    def update(self, value: float) -> float | None:
        if len(self.values) == self.period:
            self.total -= self.values[0]
        self.values.append(value)
        self.total += value
        if len(self.values) < self.period:
            return None
        return self.total / self.period

    def reset(self) -> None:
        self.values.clear()
        self.total = 0.0


class _WilderRsi:
    """Pine-compatible Wilder RSI state for close values."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.previous: float | None = None
        self.seed_gains: list[float] = []
        self.seed_losses: list[float] = []
        self.average_gain: float | None = None
        self.average_loss: float | None = None

    def update(self, value: float) -> float | None:
        if self.previous is None:
            self.previous = value
            return None

        change = value - self.previous
        self.previous = value
        gain = max(change, 0.0)
        loss = max(-change, 0.0)

        if self.average_gain is None or self.average_loss is None:
            self.seed_gains.append(gain)
            self.seed_losses.append(loss)
            if len(self.seed_gains) < self.period:
                return None
            self.average_gain = sum(self.seed_gains) / self.period
            self.average_loss = sum(self.seed_losses) / self.period
        else:
            weight = self.period - 1
            self.average_gain = (self.average_gain * weight + gain) / self.period
            self.average_loss = (self.average_loss * weight + loss) / self.period

        if self.average_loss == 0.0:
            return 100.0 if self.average_gain > 0.0 else 50.0
        relative_strength = self.average_gain / self.average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)

    def reset(self) -> None:
        self.previous = None
        self.seed_gains.clear()
        self.seed_losses.clear()
        self.average_gain = None
        self.average_loss = None


class DualMovingAveragePressureReboundConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    long_sma_period: PositiveInt = 200
    short_sma_period: PositiveInt = 10
    rsi_period: PositiveInt = 3
    rsi_threshold: PositiveFloat = 30.0
    stop_loss_pct: PositiveFloat = 5.0
    take_profit_pct: PositiveFloat = 20.0
    warmup_days: PositiveInt = 11
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DualMovingAveragePressureRebound(Strategy):
    """Long-only hourly pullback strategy migrated from FMZ strategy 442514.

    A long entry requires price above the 200-bar SMA, below the 10-bar SMA,
    and a 3-bar RSI below 30. Native reduce-only stop and limit orders preserve
    the source exits at 5% below and 20% above the filled entry price. The
    additional source close requires price above the short SMA while remaining
    below the previous bar low. On every completed bar a missing resting stop or
    target is re-submitted from the position's ``avg_px_open`` (restart safety); a
    position without a strategy record, or already through the stop, is latch-closed.
    """

    def __init__(self, config: DualMovingAveragePressureReboundConfig) -> None:
        super().__init__(config)
        if config.rsi_threshold > 100.0:
            raise ValueError("rsi_threshold must be <= 100")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.01 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.01, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._long_sma = _RollingSma(int(config.long_sma_period))
        self._short_sma = _RollingSma(int(config.short_sma_period))
        self._rsi = _WilderRsi(int(config.rsi_period))
        self._previous_low: float | None = None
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
        should_enter, should_close = self._advance(bar, trade=True)
        if self._ensure_protection(bar.close.as_double()):
            return
        if should_close:
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif should_enter and not self._has_pending():
            self._enter(bar.close.as_double())

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        long_sma = self._long_sma.update(close)
        short_sma = self._short_sma.update(close)
        rsi = self._rsi.update(close)
        is_long = self.portfolio.is_net_long(self.config.instrument_id) if trade else False
        is_flat = self.portfolio.is_flat(self.config.instrument_id) if trade else False
        should_enter = entry_signal(
            close,
            long_sma,
            short_sma,
            rsi,
            rsi_threshold=float(self.config.rsi_threshold),
            is_flat=is_flat,
        )
        should_close = rebound_exit_signal(
            close,
            short_sma,
            self._previous_low,
            is_long=is_long,
        )
        self._previous_low = bar.low.as_double()
        return should_enter, should_close

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.BUY,
                    quantity=quantity,
                ),
            )

    def on_position_opened(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self.instrument is None:
            return
        self._submit_protection(float(event.avg_px_open), event.quantity)

    def _stop_level(self, entry_price: float) -> float:
        return entry_price * (1.0 - float(self.config.stop_loss_pct) / 100.0)

    def _submit_protection(
        self, entry_price: float, quantity, *, stop: bool = True, target: bool = True,
    ) -> None:
        """Submit the reduce-only venue stop and/or target from the average entry price."""
        if stop:
            self.submit_order(
                self.order_factory.stop_market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.SELL,
                    quantity=quantity,
                    trigger_price=self.instrument.make_price(self._stop_level(entry_price)),
                    reduce_only=True,
                ),
            )
        if target:
            self.submit_order(
                self.order_factory.limit(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.SELL,
                    quantity=quantity,
                    price=self.instrument.make_price(
                        entry_price * (1.0 + float(self.config.take_profit_pct) / 100.0),
                    ),
                    reduce_only=True,
                ),
            )

    def _ensure_protection(self, close: float) -> bool:
        """Restart safety, checked on every completed bar before any entry decision.

        A long position whose resting reduce-only stop (or target) is missing gets it
        re-submitted from ``avg_px_open``. A position without this strategy's record or
        average price, a non-long position, or a price already through the stop level is
        closed through the exit latch. Returns True while the latch is active.
        """
        instrument_id = self.config.instrument_id
        if self._exit_pending:
            return self._latch_exit()
        if self.portfolio.is_flat(instrument_id):
            return False
        positions = self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
        avg = float(positions[0].avg_px_open) if positions else 0.0
        if not self.portfolio.is_net_long(instrument_id) or avg <= 0.0:
            return self._latch_exit()
        working = [
            *self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id),
            *self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id),
        ]
        protective = [o for o in working if o.is_reduce_only and o.side == OrderSide.SELL]
        has_stop = any(o.order_type == OrderType.STOP_MARKET for o in protective)
        has_target = any(o.order_type == OrderType.LIMIT for o in protective)
        if has_stop and has_target:
            return False
        if not has_stop and close <= self._stop_level(avg):
            return self._latch_exit()
        self._submit_protection(avg, positions[0].quantity, stop=not has_stop, target=not has_target)
        return False

    def _latch_exit(self) -> bool:
        """Cancel orders and keep closing reduce-only until flat with nothing pending."""
        self._exit_pending = True
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def on_position_closed(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self.cancel_all_orders(self.config.instrument_id)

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
        self._long_sma.reset()
        self._short_sma.reset()
        self._rsi.reset()
        self._previous_low = None
        self._exit_pending = False
