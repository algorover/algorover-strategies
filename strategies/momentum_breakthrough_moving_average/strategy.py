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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class PineEma:
    """Track Pine EMA values using the first observation as the seed."""

    def __init__(self, period: int) -> None:
        if period < 1:
            raise ValueError("EMA period must be positive")
        self.alpha = 2.0 / (period + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        if self.value is None:
            self.value = value
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value


@dataclass(frozen=True)
class SignalDecision:
    """Return one completed-bar action and entry bracket prices."""

    close_long: bool = False
    close_short: bool = False
    enter_side: str | None = None
    stop_price: float | None = None
    take_profit_price: float | None = None


def bracket_prices(
    *,
    entry_price: float,
    side: str,
    stop_loss_pct: float,
    take_profit_pct: float,
) -> tuple[float, float]:
    """Return the source percentage stop and take-profit prices."""
    stop_fraction = stop_loss_pct / 100.0
    take_fraction = take_profit_pct / 100.0
    if side == "LONG":
        return entry_price * (1.0 - stop_fraction), entry_price * (1.0 + take_fraction)
    if side == "SHORT":
        return entry_price * (1.0 + stop_fraction), entry_price * (1.0 - take_fraction)
    raise ValueError("side must be LONG or SHORT")


class MomentumBreakthroughSignal:
    """Translate completed OHLCV bars into the source EMA crossover lifecycle."""

    def __init__(
        self,
        *,
        ema_period: int,
        volume_ema_period: int,
        volume_multiplier: float,
        stop_loss_pct: float,
        take_profit_pct: float,
    ) -> None:
        self.price_ema = PineEma(ema_period)
        self.volume_ema = PineEma(volume_ema_period)
        self.volume_multiplier = volume_multiplier
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        self.previous_close: float | None = None
        self.previous_price_ema: float | None = None
        self.side: str | None = None
        self.stop_price: float | None = None
        self.take_profit_price: float | None = None

    def update(
        self,
        *,
        open_price: float,
        high: float,
        low: float,
        close: float,
        volume: float,
        trading_enabled: bool = True,
    ) -> SignalDecision:
        """Return the action produced by one completed source-timeframe bar."""
        price_ema = self.price_ema.update(close)
        volume_ema = self.volume_ema.update(volume)
        crossed_above = (
            self.previous_close is not None
            and self.previous_price_ema is not None
            and close > price_ema
            and self.previous_close <= self.previous_price_ema
        )
        crossed_below = (
            self.previous_close is not None
            and self.previous_price_ema is not None
            and close < price_ema
            and self.previous_close >= self.previous_price_ema
        )
        self.previous_close = close
        self.previous_price_ema = price_ema

        if not trading_enabled:
            return SignalDecision()

        close_long, close_short = self._bracket_exit(
            open_price=open_price,
            high=high,
            low=low,
        )
        if close_long or close_short:
            self.side = None
            self.stop_price = None
            self.take_profit_price = None

        enter_side: str | None = None
        high_volume = volume > volume_ema * self.volume_multiplier
        if crossed_above and high_volume:
            enter_side = "LONG"
        elif crossed_below and high_volume:
            enter_side = "SHORT"

        if enter_side is not None:
            self.side = enter_side
            self.stop_price, self.take_profit_price = bracket_prices(
                entry_price=close,
                side=enter_side,
                stop_loss_pct=self.stop_loss_pct,
                take_profit_pct=self.take_profit_pct,
            )

        return SignalDecision(
            close_long=close_long,
            close_short=close_short,
            enter_side=enter_side,
            stop_price=self.stop_price if enter_side is not None else None,
            take_profit_price=self.take_profit_price if enter_side is not None else None,
        )

    def _bracket_exit(self, *, open_price: float, high: float, low: float) -> tuple[bool, bool]:
        """Resolve stop and limit touches with TradingView's deterministic bar path."""
        if self.side is None or self.stop_price is None or self.take_profit_price is None:
            return False, False
        stop_hit = low <= self.stop_price if self.side == "LONG" else high >= self.stop_price
        profit_hit = high >= self.take_profit_price if self.side == "LONG" else low <= self.take_profit_price
        if not stop_hit and not profit_hit:
            return False, False
        if stop_hit and profit_hit:
            high_first = abs(open_price - high) < abs(open_price - low)
            profit_first = high_first if self.side == "LONG" else not high_first
            stop_hit = not profit_first
        closed = stop_hit or profit_hit
        return self.side == "LONG" and closed, self.side == "SHORT" and closed


STRATEGY_SLUG = "momentum-breakthrough-moving-average"


class MomentumBreakthroughMovingAverageConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 435776 configuration with representable source defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "3-MINUTE-LAST-INTERNAL"
    ema_period: PositiveInt = 458
    volume_ema_period: PositiveInt = 21
    volume_multiplier: PositiveFloat = 1.5
    stop_loss_pct: PositiveFloat = 1.0
    take_profit_pct: PositiveFloat = 2.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.000061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0000734


class MomentumBreakthroughMovingAverage(Strategy):
    """Trade high-volume crosses of close through the source 458-period EMA.

    Managed runtime contract (Strategy Refactor V3): the legacy fixed 1-unit order (and
    the doubled netting reversal) is replaced by the shared capital-fraction decision
    with the Runtime exposure snapshot (``order_fraction`` maps 1 HYPE at the
    benchmark-window median close at leverage 10). A reversal closes the opposite
    position reduce-only first and opens only once flat with nothing pending. A source
    stop-loss or take-profit exit cancels open orders and closes reduce-only through a
    persistent latch until flat with nothing pending; no entry on that path. When the
    in-memory bracket does not describe the held position (for example after a restart
    or a deferred reversal), the source percentage levels are rebuilt from the actual
    average entry price, and a position without a strategy position record is closed.
    """

    def __init__(self, config: MomentumBreakthroughMovingAverageConfig) -> None:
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
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta != requested.spec.timedelta:
            raise ValueError("input bar interval must match signal_bar_spec")
        self.signal_bar_type = config.bar_type
        self.signal = self._new_signal()
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def _new_signal(self) -> MomentumBreakthroughSignal:
        """Return clean indicator and position state for startup or reset."""
        return MomentumBreakthroughSignal(
            ema_period=self.config.ema_period,
            volume_ema_period=self.config.volume_ema_period,
            volume_multiplier=self.config.volume_multiplier,
            stop_loss_pct=self.config.stop_loss_pct,
            take_profit_pct=self.config.take_profit_pct,
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_signal(data, trading_enabled=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A reversal that could not open before the next bar is stale; the new bar decides.
        self._deferred_entry = None
        orphan = self._sync_bracket()
        decision = self._update_signal(bar, trading_enabled=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        bracket_hit = (decision.close_long and is_long) or (decision.close_short and is_short)
        if self._exit_pending or orphan or bracket_hit:
            if self._latch_exit(is_long or is_short):
                return
        if self._has_pending():
            return
        if decision.enter_side is not None:
            side = OrderSide.BUY if decision.enter_side == "LONG" else OrderSide.SELL
            self._reverse_to(side, bar.close.as_double())

    def _sync_bracket(self) -> bool:
        """Rebuild the source bracket from the actual fill when it does not match the position.

        Returns True for a net position without a strategy position record, which is closed.
        """
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        if not (is_long or self.portfolio.is_net_short(trade_id)):
            return False
        positions = self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        if not positions:
            return True
        side = "LONG" if is_long else "SHORT"
        signal = self.signal
        if signal.side == side and signal.stop_price is not None and signal.take_profit_price is not None:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        signal.side = side
        signal.stop_price, signal.take_profit_price = bracket_prices(
            entry_price=entry,
            side=side,
            stop_loss_pct=float(self.config.stop_loss_pct),
            take_profit_pct=float(self.config.take_profit_pct),
        )
        return False

    def _update_signal(self, bar: Bar, *, trading_enabled: bool) -> SignalDecision:
        """Convert a Nautilus bar into plain numeric source inputs."""
        return self.signal.update(
            open_price=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            volume=bar.volume.as_double(),
            trading_enabled=trading_enabled,
        )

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

    def _is_in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _reverse_to(self, side: OrderSide, price: float) -> None:
        """Open from flat, or close the opposite position first and open once flat."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            # Close reduce-only first; the new side opens only once flat with nothing pending.
            self._deferred_entry = (side, price)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        self._try_deferred_entry()

    def on_order_canceled(self, event) -> None:
        self._try_deferred_entry()

    def _try_deferred_entry(self) -> None:
        deferred = self._deferred_entry
        if deferred is None or self._exit_pending:
            return
        if self._is_in_position() or self._has_pending():
            return
        self._deferred_entry = None
        side, price = deferred
        self._enter(side, price)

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.signal = self._new_signal()
        self._exit_pending = False
        self._deferred_entry = None
