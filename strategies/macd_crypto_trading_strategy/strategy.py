from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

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

STRATEGY_SLUG = "macd-crypto-trading-strategy"


SUPPORTED_PRICE_SOURCES = frozenset(
    {"close", "high", "low", "open", "hl2", "hlc3", "hlcc4", "ohlc4"},
)


def fmz_action(histogram: float, position: str) -> str | None:
    """Return the position action for the PineScript histogram condition."""
    if histogram > 0.0:
        if position == "SHORT":
            return "REVERSE_LONG"
        if position == "FLAT":
            return "ENTER_LONG"
        return None
    if histogram < 0.0:
        if position == "LONG":
            return "REVERSE_SHORT"
        if position == "FLAT":
            return "ENTER_SHORT"
    return None


def bar_source(
    source: str,
    *,
    open_price: float,
    high: float,
    low: float,
    close: float,
) -> float:
    """Return the PineScript price-source value for one completed bar."""
    if source == "open":
        return open_price
    if source == "high":
        return high
    if source == "low":
        return low
    if source == "close":
        return close
    if source == "hl2":
        return (high + low) / 2.0
    if source == "hlc3":
        return (high + low + close) / 3.0
    if source == "hlcc4":
        return (high + low + close + close) / 4.0
    if source == "ohlc4":
        return (open_price + high + low + close) / 4.0
    raise ValueError(f"Unsupported price source: {source}")


class _RollingSma:
    """Maintain the fixed-window SMA used by the PineScript oscillator."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque()
        self.total = 0.0

    @property
    def initialized(self) -> bool:
        return len(self.values) == self.period

    @property
    def value(self) -> float:
        if not self.initialized:
            raise RuntimeError("SMA value is unavailable before initialization")
        return self.total / self.period

    def update_raw(self, value: float) -> None:
        self.values.append(value)
        self.total += value
        if len(self.values) > self.period:
            self.total -= self.values.popleft()

    def reset(self) -> None:
        self.values.clear()
        self.total = 0.0


class MacdCryptoTradingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ MACD crypto strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    signal_length: PositiveInt = 9
    price_source: str = "close"
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 5000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.128638
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.155


class MacdCryptoTradingStrategy(Strategy):
    """Bar-based migration of FMZ strategy 440073.

    Managed runtime contract: opening orders go only through the shared
    capital-fraction decision with the Runtime exposure snapshot. A histogram sign
    change closes the open position reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending. A net position
    without a strategy position record is closed the same way.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing (legacy fixed 0.01 BTC
    mapped to order_fraction from the benchmark-window median close), close-then-open
    reversal, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: MacdCryptoTradingStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.fast_length >= config.slow_length:
            raise ValueError("MACD fast length must be less than slow length")
        if config.price_source not in SUPPORTED_PRICE_SOURCES:
            raise ValueError(f"Unsupported price source: {config.price_source}")
        self.instrument: Instrument | None = None
        self.fast_sma = _RollingSma(config.fast_length)
        self.slow_sma = _RollingSma(config.slow_length)
        self.signal_ema = ExponentialMovingAverage(config.signal_length)
        self.macd = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        long_sig, short_sig = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )):
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if not (long_sig or short_sig) or self._has_pending_orders():
            return
        position = "LONG" if is_long else "SHORT" if is_short else "FLAT"
        action = fmz_action(1.0 if long_sig else -1.0, position)
        if action is None:
            return
        side = OrderSide.BUY if action in ("ENTER_LONG", "REVERSE_LONG") else OrderSide.SELL
        close = bar.close.as_double()
        if action.startswith("REVERSE"):
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._enter(side, price)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        """Update the oscillator; return (histogram > 0, histogram < 0) on live bars."""
        source = bar_source(
            self.config.price_source,
            open_price=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )
        self.fast_sma.update_raw(source)
        self.slow_sma.update_raw(source)
        if not self.fast_sma.initialized or not self.slow_sma.initialized:
            return False, False

        self.macd = self.fast_sma.value - self.slow_sma.value
        self.signal_ema.update_raw(self.macd)
        if not trade or not self.signal_ema.initialized:
            return False, False
        histogram = self.macd - self.signal_ema.value
        return histogram > 0.0, histogram < 0.0

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average fill; a missing record fails closed."""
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending_orders(self) -> bool:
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
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast_sma.reset()
        self.slow_sma.reset()
        self.signal_ema.reset()
        self.macd = 0.0
        self._exit_pending = False
        self._deferred_entry = None
