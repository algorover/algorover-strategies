from __future__ import annotations

from dataclasses import dataclass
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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "momentum-breakout-mean-reversion"


class MomentumBreakoutMeanReversionConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_period: PositiveInt = 3
    max_profit_closes: PositiveInt = 5
    max_bars: PositiveInt = 10
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.000734


@dataclass(frozen=True)
class _SignalResult:
    enter_long: bool
    exit_long: bool
    bars_since_entry: int
    profit_close_count: int


class _SignalState:
    """Evaluate the FMZ bar conditions without depending on the trading engine."""

    def __init__(self, *, ema_period: int, max_profit_closes: int, max_bars: int) -> None:
        self.ema_period = ema_period
        self.max_profit_closes = max_profit_closes
        self.max_bars = max_bars
        self._ema_seed: list[float] = []
        self._ema: float | None = None
        self._previous_open: float | None = None
        self._previous_close: float | None = None
        self._previous_volume: float | None = None
        self.bars_since_entry = 0
        self.profit_close_count = 0

    def advance(
        self,
        *,
        open_: float,
        high: float,
        low: float,
        close: float,
        volume: float,
        in_position: bool,
        position_avg_price: float | None,
    ) -> _SignalResult:
        """Advance one bar and return entry, exit, and lifecycle state."""
        ema = self._update_ema(close)

        if in_position:
            self.bars_since_entry += 1
            if (
                position_avg_price is not None
                and close > position_avg_price
                and self.bars_since_entry > 1
            ):
                self.profit_close_count += 1
        else:
            self.bars_since_entry = 0
            self.profit_close_count = 0

        has_previous = (
            self._previous_open is not None
            and self._previous_close is not None
            and self._previous_volume is not None
        )
        ohlc = (open_ + high + low + close) / 4.0
        body_breakout = has_previous and (
            close < min(self._previous_open, self._previous_close)
            or close > max(self._previous_open, self._previous_close)
        )
        enter_long = bool(
            not in_position
            and ema is not None
            and close < ema
            and open_ > ohlc
            and has_previous
            and volume <= self._previous_volume
            and body_breakout
        )
        exit_long = bool(
            in_position
            and (
                self.bars_since_entry - 1 >= self.max_bars
                or self.profit_close_count >= self.max_profit_closes
            )
        )

        self._previous_open = open_
        self._previous_close = close
        self._previous_volume = volume
        return _SignalResult(
            enter_long=enter_long,
            exit_long=exit_long,
            bars_since_entry=self.bars_since_entry,
            profit_close_count=self.profit_close_count,
        )

    def _update_ema(self, close: float) -> float | None:
        if self._ema is None:
            self._ema_seed.append(close)
            if len(self._ema_seed) < self.ema_period:
                return None
            self._ema = sum(self._ema_seed) / float(self.ema_period)
            return self._ema

        alpha = 2.0 / float(self.ema_period + 1)
        self._ema = alpha * close + (1.0 - alpha) * self._ema
        return self._ema

    def reset(self) -> None:
        self._ema_seed.clear()
        self._ema = None
        self._previous_open = None
        self._previous_close = None
        self._previous_volume = None
        self.bars_since_entry = 0
        self.profit_close_count = 0


class MomentumBreakoutMeanReversion(Strategy):
    """Long-only FMZ momentum breakout strategy with EMA and timed exits.

    Managed runtime contract (Strategy Refactor V3): the legacy fixed 1-unit order is
    replaced by the shared capital-fraction decision with the Runtime exposure snapshot
    (``order_fraction`` maps 1 HYPE at the benchmark-window median close). Entries open
    only from flat with nothing pending. The added ``stop_loss_pct`` loss exit (not in
    the source) closes reduce-only when a completed bar low breaches the percentage below
    the actual average entry price, then latches (cancel open orders, keep closing) until
    flat with nothing pending; no entry on that path. A position without a strategy
    position record (for example after a restart) is closed.
    """

    def __init__(self, config: MomentumBreakoutMeanReversionConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalState(
            ema_period=int(config.ema_period),
            max_profit_closes=int(config.max_profit_closes),
            max_bars=int(config.max_bars),
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._advance(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._advance(bar, allow_orders=True)

    def _advance(self, bar: Bar, *, allow_orders: bool) -> None:
        in_position = self.portfolio.is_net_long(self.config.instrument_id)
        result = self._signals.advance(
            open_=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            volume=bar.volume.as_double(),
            in_position=in_position,
            position_avg_price=self._position_avg_price() if in_position else None,
        )
        if not allow_orders:
            return
        if self._risk_exit(bar) or self._has_pending():
            return
        if result.exit_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if result.enter_long and not self._is_in_position():
            self._enter(OrderSide.BUY, bar.close.as_double())

    def _position_avg_price(self) -> float | None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _quantity(self, price: float):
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

    def _is_in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )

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
        self._deferred_entry = None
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals.reset()
        self._exit_pending = False
        self._deferred_entry = None
