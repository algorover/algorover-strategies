from __future__ import annotations

from datetime import timedelta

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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-sma-crossover-momentum"


class EmaSmaCrossoverMomentumStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the daily EMA and SMA crossover strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 9
    sma30_length: PositiveInt = 30
    sma50_length: PositiveInt = 50
    sma200_length: PositiveInt = 200
    sma325_length: PositiveInt = 325
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 325
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0186
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.025


class EmaSmaCrossoverMomentumStrategy(Strategy):
    """Open long on the fast crossover and close on either exit crossover.

    Managed runtime contract: one long position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot (the legacy
    fixed 1.0 ETH maps to ``order_fraction``). Added risk exit:
    ``stop_loss_pct`` below the actual average fill on completed bars; a hit,
    or a long without a strategy position record (e.g. after a restart),
    cancels orders and latches reduce-only closes until flat. Stopping the
    strategy now also closes the position reduce-only.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, fill-based
    percent stop, exit latch and shutdown close.
    """

    def __init__(self, config: EmaSmaCrossoverMomentumStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.ema = ExponentialMovingAverage(config.ema_length)
        self.sma30 = SimpleMovingAverage(config.sma30_length)
        self.sma50 = SimpleMovingAverage(config.sma50_length)
        self.sma200 = SimpleMovingAverage(config.sma200_length)
        self.sma325 = SimpleMovingAverage(config.sma325_length)

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        buy_signal, sell_signal = self._advance(bar.close.as_double())
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if (
            is_long
            and not self._exit_pending
            and self._stop_hit(long=True, high=bar.high.as_double(), low=bar.low.as_double())
        ):
            self._exit_pending = True
        if self._exit_pending:
            self._run_exit_latch()
            return
        if self._has_pending():
            return

        # The source evaluates its close after its entry, so an exit signal wins.
        if sell_signal:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if buy_signal and not is_long:
            self._enter_long(bar.close.as_double())

    def _advance(self, close: float) -> tuple[bool, bool]:
        """Update all source averages and return `(buy_signal, sell_signal)`."""
        previous_ema = self.ema.value if self.ema.initialized else None
        previous_sma30 = self.sma30.value if self.sma30.initialized else None
        previous_sma50 = self.sma50.value if self.sma50.initialized else None

        self.ema.update_raw(close)
        self.sma30.update_raw(close)
        self.sma50.update_raw(close)
        self.sma200.update_raw(close)
        self.sma325.update_raw(close)

        crossed_above_30 = (
            previous_ema is not None
            and previous_sma30 is not None
            and self.ema.value > self.sma30.value
            and previous_ema <= previous_sma30
        )
        crossed_below_30 = (
            previous_ema is not None
            and previous_sma30 is not None
            and self.ema.value < self.sma30.value
            and previous_ema >= previous_sma30
        )
        crossed_below_50 = (
            previous_ema is not None
            and previous_sma50 is not None
            and self.ema.value < self.sma50.value
            and previous_ema >= previous_sma50
        )
        return crossed_above_30, crossed_below_30 or crossed_below_50

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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

    def _stop_hit(self, *, long: bool, high: float, low: float) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        positions = self._open_positions()
        # No strategy position record or fill price (e.g. after restart): exit, never hold blind.
        avg = float(positions[0].avg_px_open) if positions else 0.0
        if avg <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if long:
            return low * 100.0 <= avg * (100.0 - pct)
        return high * 100.0 >= avg * (100.0 + pct)

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)) + list(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _run_exit_latch(self) -> None:
        """Cancel orders and keep closing reduce-only until actually flat with no orders."""
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._open_orders():
            self._exit_pending = False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.ema.reset()
        self.sma30.reset()
        self.sma50.reset()
        self.sma200.reset()
        self.sma325.reset()
        self._exit_pending = False
