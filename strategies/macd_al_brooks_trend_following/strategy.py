from __future__ import annotations

from collections import deque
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
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "macd-al-brooks-trend-following"


def fmz_signal(
    *,
    close: float,
    open_price: float,
    sma: float,
    macd_line: float,
    signal_line: float,
    candle_type: str,
) -> str:
    """Return LONG, SHORT, or FLAT from the executable PineScript conditions."""
    price = close if candle_type == "Close" else open_price
    if price > sma and macd_line > 0.0 and macd_line > signal_line:
        return "LONG"
    if price < sma and macd_line < 0.0 and macd_line < signal_line:
        return "SHORT"
    return "FLAT"


def protective_prices(
    close: float,
    direction: str,
    stop_loss_buffer: float,
    risk_reward_ratio: float,
) -> tuple[float, float]:
    """Return the stop and take-profit prices recalculated by each active signal."""
    risk = close * stop_loss_buffer
    if direction == "LONG":
        return close - risk, close + risk * risk_reward_ratio
    if direction == "SHORT":
        return close + risk, close - risk * risk_reward_ratio
    raise ValueError("Direction must be LONG or SHORT")


def protective_exit(
    direction: str,
    low: float,
    high: float,
    stop_price: float,
    take_profit_price: float,
) -> str | None:
    """Return the touched protective exit, using stop priority for ambiguous bars."""
    if direction == "LONG":
        if low <= stop_price:
            return "STOP"
        if high >= take_profit_price:
            return "TAKE_PROFIT"
    elif direction == "SHORT":
        if high >= stop_price:
            return "STOP"
        if low <= take_profit_price:
            return "TAKE_PROFIT"
    return None


class _RollingSma:
    """Maintain the close-price SMA used by the trend condition."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)
        self.total = 0.0

    @property
    def initialized(self) -> bool:
        return len(self.values) == self.period

    @property
    def value(self) -> float:
        return self.total / self.period

    def update_raw(self, value: float) -> None:
        if len(self.values) == self.period:
            self.total -= self.values[0]
        self.values.append(value)
        self.total += value

    def reset(self) -> None:
        self.values.clear()
        self.total = 0.0


class _Macd:
    """Calculate PineScript's fixed 12/26/9 close-price MACD."""

    def __init__(self) -> None:
        self.fast = ExponentialMovingAverage(12)
        self.slow = ExponentialMovingAverage(26)
        self.signal = ExponentialMovingAverage(9)
        self.line = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    def update_raw(self, close: float) -> None:
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        if not self.fast.initialized or not self.slow.initialized:
            return
        self.line = self.fast.value - self.slow.value
        self.signal.update_raw(self.line)

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.line = 0.0


class MacdAlBrooksTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ MACD and Al Brooks trend strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 52
    risk_reward_ratio: PositiveFloat = 2.0
    stop_loss_buffer: PositiveFloat = 0.01
    candle_type: str = "Close"
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 5000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.372035
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.45


class MacdAlBrooksTrendFollowing(Strategy):
    """Bar-based migration of FMZ strategy 482678.

    Managed runtime contract (Strategy Refactor V3): the legacy fixed ``order_quantity`` is
    replaced by the shared capital-fraction decision with the Runtime exposure snapshot.
    A reversal closes the opposite position reduce-only first and opens only once flat
    with nothing pending. The source's signal-refreshed stop/take-profit levels are kept;
    because they re-anchor to each signal close, the added ``stop_loss_pct`` loss exit
    (not in the source) closes reduce-only when a completed bar breaches the percentage
    from the actual average entry price, then latches (cancel open orders, keep closing)
    until flat with nothing pending; no entry on that path.
    """

    def __init__(self, config: MacdAlBrooksTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.candle_type not in {"Close", "Open"}:
            raise ValueError("Candle type must be Close or Open")
        if config.risk_reward_ratio < 1.0:
            raise ValueError("Risk/reward ratio must be at least 1.0")
        if config.stop_loss_buffer < 0.001:
            raise ValueError("Stop-loss buffer must be at least 0.001")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.sma = _RollingSma(config.length)
        self.macd = _Macd()
        self.stop_price: float | None = None
        self.take_profit_price: float | None = None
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
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        # A reversal that could not open before the next bar is stale; the new bar decides.
        self._deferred_entry = None
        if self._risk_exit(bar):
            # Keep indicators current while the exit latch is active; no entry on this path.
            self._clear_protection()
            self._process_bar(bar, trade=False)
            return
        self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, *, trade: bool) -> None:
        close = bar.close.as_double()
        self.sma.update_raw(close)
        self.macd.update_raw(close)
        if not self.sma.initialized or not self.macd.initialized:
            return
        if not trade or self._has_pending_orders():
            return

        position = self._position()
        if (
            position != "FLAT"
            and self.stop_price is not None
            and self.take_profit_price is not None
            and protective_exit(
                position,
                bar.low.as_double(),
                bar.high.as_double(),
                self.stop_price,
                self.take_profit_price,
            )
            is not None
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_protection()
            return

        direction = fmz_signal(
            close=close,
            open_price=bar.open.as_double(),
            sma=self.sma.value,
            macd_line=self.macd.line,
            signal_line=self.macd.signal.value,
            candle_type=self.config.candle_type,
        )
        if direction == "FLAT":
            if position != "FLAT":
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_protection()
            return

        if direction != position:
            side = OrderSide.BUY if direction == "LONG" else OrderSide.SELL
            if position != "FLAT":
                self._reverse(side, close)
            else:
                self._enter(side, close)
        self.stop_price, self.take_profit_price = protective_prices(
            close,
            direction,
            self.config.stop_loss_buffer,
            self.config.risk_reward_ratio,
        )

    def _position(self) -> str:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "SHORT"
        return "FLAT"

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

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

    def on_position_closed(self, event) -> None:
        self._try_deferred_entry()

    def on_order_canceled(self, event) -> None:
        self._try_deferred_entry()

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only once flat with nothing pending."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_deferred_entry(self) -> None:
        deferred = self._deferred_entry
        if deferred is None or self._exit_pending:
            return
        if self._is_in_position() or self._has_pending():
            return
        self._deferred_entry = None
        side, price = deferred
        self._enter(side, price)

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

    def _clear_protection(self) -> None:
        self.stop_price = None
        self.take_profit_price = None

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.sma.reset()
        self.macd.reset()
        self._clear_protection()
        self._exit_pending = False
        self._deferred_entry = None
