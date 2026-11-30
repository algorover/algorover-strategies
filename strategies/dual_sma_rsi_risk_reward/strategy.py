from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-sma-rsi-risk-reward"


class DualSmaRsiRiskRewardConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_sma_length: PositiveInt = 9
    long_sma_length: PositiveInt = 21
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 65.0
    rsi_oversold: PositiveFloat = 35.0
    atr_length: PositiveInt = 14
    atr_multiplier: PositiveFloat = 1.5
    risk_reward_ratio: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.7671


class DualSmaRsiRiskReward(Strategy):
    """Trade SMA/RSI momentum and close positions at a fixed ATR target.

    The source evaluates one-hour bars. It enters long when the short SMA is
    above the long SMA and RSI is below the oversold threshold; the short rule
    is symmetric. The Pine source calculates an ATR stop distance but never
    submits a stop order. Its unconditional take-profit exit also makes the
    separate 180-bar gate ineffective, so this port keeps only the active
    fixed take-profit behavior.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot, and only while flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing (replaces the fixed
    order_quantity), stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DualSmaRsiRiskRewardConfig) -> None:
        super().__init__(config)
        if config.short_sma_length >= config.long_sma_length:
            raise ValueError("short_sma_length must be less than long_sma_length")
        if config.rsi_oversold >= config.rsi_overbought:
            raise ValueError("rsi_oversold must be less than rsi_overbought")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._short_sma = SimpleMovingAverage(int(config.short_sma_length))
        self._long_sma = SimpleMovingAverage(int(config.long_sma_length))
        self._rsi = RelativeStrengthIndex(
            int(config.rsi_length),
            ma_type=MovingAverageType.WILDER,
        )
        self._atr = AverageTrueRange(
            int(config.atr_length),
            ma_type=MovingAverageType.WILDER,
        )
        self._take_profit_price = 0.0
        self._exit_pending = False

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.signal_bar_type:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            self._take_profit_price = 0.0
            if self._latch_exit(in_position):
                self._advance(bar)
                return
            is_long = is_short = False
        if self._take_profit_hit(bar, is_long=is_long, is_short=is_short):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._take_profit_price = 0.0
            return

        long_signal, short_signal = self._advance(bar)
        if is_long or is_short or self._has_pending() or not self._ready():
            return

        close = bar.close.as_double()
        atr = float(self._atr.value)
        target_distance = (
            atr
            * float(self.config.atr_multiplier)
            * float(self.config.risk_reward_ratio)
        )
        if long_signal:
            self._take_profit_price = close + target_distance
            self._enter(OrderSide.BUY, close)
        elif short_signal:
            self._take_profit_price = close - target_distance
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar) -> tuple[bool, bool]:
        """Update indicators and return the current long and short signals."""
        close = bar.close.as_double()
        self._short_sma.update_raw(close)
        self._long_sma.update_raw(close)
        self._rsi.update_raw(close)
        self._atr.handle_bar(bar)
        if not self._ready():
            return False, False
        short_sma = float(self._short_sma.value)
        long_sma = float(self._long_sma.value)
        rsi = float(self._rsi.value) * 100.0
        return (
            short_sma > long_sma and rsi < float(self.config.rsi_oversold),
            short_sma < long_sma and rsi > float(self.config.rsi_overbought),
        )

    def _ready(self) -> bool:
        return (
            self._short_sma.initialized
            and self._long_sma.initialized
            and self._rsi.initialized
            and self._atr.initialized
        )

    def _take_profit_hit(self, bar: Bar, *, is_long: bool, is_short: bool) -> bool:
        if self._take_profit_price <= 0.0:
            return False
        if is_long:
            return bar.high.as_double() >= self._take_profit_price
        if is_short:
            return bar.low.as_double() <= self._take_profit_price
        return False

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
            self._take_profit_price = 0.0
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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
        self._short_sma.reset()
        self._long_sma.reset()
        self._rsi.reset()
        self._atr.reset()
        self._take_profit_price = 0.0
        self._exit_pending = False
