from __future__ import annotations

from collections import deque
from datetime import timedelta
from statistics import pstdev

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "momentum-oscillation-trading-strategy"
STOP_LOSS_PCT_MIN = 0.1
STOP_LOSS_PCT_MAX = 99.99


def crossing_signals(
    previous_close: float,
    previous_basis: float,
    close: float,
    basis: float,
) -> tuple[bool, bool]:
    """Return the source long and short crossing signals."""
    enter_long = previous_close < previous_basis and close >= basis
    enter_short = previous_close > previous_basis and close <= basis
    return enter_long, enter_short


def exit_signal(
    side: OrderSide,
    close: float,
    entry_price: float,
    target_percent: float,
    stop_loss_percent: float,
) -> bool:
    """Return whether a close-price target or stop has been reached."""
    target_ratio = target_percent / 100.0
    stop_ratio = stop_loss_percent / 100.0
    if side == OrderSide.BUY:
        return close >= entry_price * (1.0 + target_ratio) or close <= entry_price * (
            1.0 - stop_ratio
        )
    return close <= entry_price * (1.0 - target_ratio) or close >= entry_price * (
        1.0 + stop_ratio
    )


class MomentumOscillationTradingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 20
    mult: PositiveFloat = 2.0
    target_percent: PositiveFloat = 0.5
    stop_loss_percent: PositiveFloat = 95.0
    warmup_days: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00075065
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00090078


class MomentumOscillationTradingStrategy(Strategy):
    """Trade close/SMA crossings with close-price targets and stops.

    The Bollinger bands are retained from FMZ strategy 432804, although the
    source entry conditions use only their SMA basis. Orders are submitted only
    while flat, and exits do not reverse the position on the same bar.

    Strategy Refactor V3: the legacy fixed ``order_quantity`` (1 SOL) is replaced by the
    shared capital-fraction decision with the Runtime exposure snapshot. Source
    close-price target/stop levels and the added ``stop_loss_pct`` loss exit (the
    source 95% stop is effectively inert) are anchored on the actual average fill; a
    position without a strategy position record (for example after a restart) is
    closed. Exits cancel open orders and latch reduce-only closes until actually flat.
    """

    def __init__(self, config: MomentumOscillationTradingStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction must not exceed max_total_exposure_fraction")
        if not STOP_LOSS_PCT_MIN <= float(config.stop_loss_pct) <= STOP_LOSS_PCT_MAX:
            raise ValueError("stop_loss_pct must be within [0.1, 99.99]")
        if not STOP_LOSS_PCT_MIN <= float(config.stop_loss_percent) <= STOP_LOSS_PCT_MAX:
            raise ValueError("stop_loss_percent must be within [0.1, 99.99]")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._basis = SimpleMovingAverage(int(config.length))
        self._closes: deque[float] = deque(maxlen=int(config.length))
        self._previous_close: float | None = None
        self._previous_basis: float | None = None
        self._last_bands: tuple[float, float, float] | None = None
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
        signals = self._advance(bar, trade=True)
        if self._exit_pending and self._latch_exit():
            return
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        if is_long or is_short:
            if self._exit_hit(bar, is_long=is_long):
                self._latch_exit()
            return
        if signals is None or self._has_pending():
            return

        enter_long, enter_short = signals
        close = bar.close.as_double()
        if enter_long:
            self._enter(OrderSide.BUY, close)
        elif enter_short:
            self._enter(OrderSide.SELL, close)

    def _exit_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Source close-price target/stop plus the added bar-extreme percent stop.

        Both are anchored on the actual average fill; a position without a strategy
        position record has no recoverable entry and is exited, never held unprotected.
        """
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        side = OrderSide.BUY if is_long else OrderSide.SELL
        if exit_signal(
            side,
            bar.close.as_double(),
            entry,
            float(self.config.target_percent),
            float(self.config.stop_loss_percent),
        ):
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= entry * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= entry * (100.0 + pct)

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry runs on this path.
        """
        self._exit_pending = True
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        self._closes.append(close)
        self._basis.update_raw(close)
        basis_value = self._basis.value
        if basis_value is None or len(self._closes) < int(self.config.length):
            return None

        basis = float(basis_value)
        deviation = float(self.config.mult) * pstdev(self._closes)
        self._last_bands = (basis, basis + deviation, basis - deviation)
        signals = None
        if self._previous_close is not None and self._previous_basis is not None:
            signals = crossing_signals(
                self._previous_close,
                self._previous_basis,
                close,
                basis,
            )
        self._previous_close = close
        self._previous_basis = basis
        if not trade:
            return None
        return signals

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._basis.reset()
        self._previous_close = None
        self._previous_basis = None
        self._last_bands = None
        self._exit_pending = False
