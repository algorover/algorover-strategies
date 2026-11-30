from __future__ import annotations

from collections import deque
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

STRATEGY_SLUG = "ema-trend-round-number-breakout"


@dataclass(frozen=True)
class EmaRoundBreakoutSignal:
    """Return the completed-bar entry and previously active exit decisions."""

    entry_side: str | None
    exit_long: bool
    exit_short: bool
    ema: float


class EmaRoundBreakoutModel:
    """Evaluate the effective Pine expressions on completed OHLC bars."""

    def __init__(
        self,
        ema_length: int = 20,
        stop_loss_percent: float = 1.0,
        take_profit_percent: float = 1.5,
    ) -> None:
        if ema_length < 1:
            raise ValueError("ema_length must be positive")
        if stop_loss_percent <= 0 or take_profit_percent <= 0:
            raise ValueError("exit percentages must be positive")
        self.ema_length = ema_length
        self.stop_loss_rate = stop_loss_percent / 100.0
        self.take_profit_rate = take_profit_percent / 100.0
        self._seed_closes: deque[float] = deque(maxlen=ema_length)
        self._ema: float | None = None
        self._previous_open: float | None = None
        self._previous_close: float | None = None

    def update(self, open_price: float, high: float, low: float, close: float) -> EmaRoundBreakoutSignal | None:
        """Append one bar and return a decision once the Pine EMA is initialized."""
        if high < max(open_price, close) or low > min(open_price, close):
            raise ValueError("bar prices are inconsistent")

        previous_open = self._previous_open
        previous_close = self._previous_close
        ema = self._update_ema(close)
        self._previous_open = open_price
        self._previous_close = close
        if ema is None or previous_open is None or previous_close is None:
            return None

        bullish = close > previous_open and open_price < previous_close and close > ema
        bearish = close < previous_open and open_price > previous_close and close < ema
        return EmaRoundBreakoutSignal(
            entry_side="BUY" if bullish else "SELL" if bearish else None,
            exit_long=(
                high >= previous_close * (1.0 + self.take_profit_rate)
                or low <= previous_close * (1.0 - self.stop_loss_rate)
            ),
            exit_short=(
                low <= previous_close * (1.0 - self.take_profit_rate)
                or high >= previous_close * (1.0 + self.stop_loss_rate)
            ),
            ema=ema,
        )

    def _update_ema(self, close: float) -> float | None:
        if self._ema is None:
            self._seed_closes.append(close)
            if len(self._seed_closes) < self.ema_length:
                return None
            self._ema = sum(self._seed_closes) / self.ema_length
            return self._ema
        alpha = 2.0 / (self.ema_length + 1.0)
        self._ema = alpha * close + (1.0 - alpha) * self._ema
        return self._ema

    def reset(self) -> None:
        """Restore the model to its pre-data state."""
        self.__init__(
            ema_length=self.ema_length,
            stop_loss_percent=self.stop_loss_rate * 100.0,
            take_profit_percent=self.take_profit_rate * 100.0,
        )


class EmaTrendRoundNumberBreakoutStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 478736 configuration with the original numeric defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    round_number_interval: PositiveInt = 5
    ema_length: PositiveInt = 20
    stop_loss_percent: PositiveFloat = 1.0
    take_profit_percent: PositiveFloat = 1.5
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 1
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.2
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.24


class EmaTrendRoundNumberBreakoutStrategy(Strategy):
    """Preserve the effective engulfing, EMA, reversal, and rolling exits.

    The source 200 percent equity sizing maps to managed ``leverage`` 10 x
    ``order_fraction`` 0.2 of ``initial_capital``; the source one-order double-size
    reversal is replaced by close-then-open.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. An opposite signal closes the
    open position reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. The rolling close-relative source exits are kept;
    the added ``stop_loss_pct`` loss exit (not in the source) closes when a completed
    bar breaches the percentage from the actual average entry price.
    Exits latch (cancel open orders, keep closing reduce-only) until actually flat
    with nothing pending; no entry is taken on that path.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: EmaTrendRoundNumberBreakoutStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        if not 0.01 <= config.stop_loss_percent < 100.0:
            raise ValueError("stop_loss_percent must be in [0.01, 100)")
        if not 0.01 <= config.take_profit_percent < 100.0:
            raise ValueError("take_profit_percent must be in [0.01, 100)")
        self.instrument: Instrument | None = None
        self.model = EmaRoundBreakoutModel(
            config.ema_length,
            float(config.stop_loss_percent),
            float(config.take_profit_percent),
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        close = bar.close.as_double()
        signal = self._advance(bar, trade=allow_orders)
        if not allow_orders:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None

        position_side = self._position_side()
        in_position = position_side is not None
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=position_side == "LONG",
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            position_side = None
        if signal is None:
            return
        if (position_side == "LONG" and signal.exit_long) or (
            position_side == "SHORT" and signal.exit_short
        ):
            self._latch_exit(True)
            return
        if signal.entry_side is None or self._has_pending():
            return

        desired_side = "LONG" if signal.entry_side == "BUY" else "SHORT"
        if position_side == desired_side:
            return
        side = OrderSide.BUY if signal.entry_side == "BUY" else OrderSide.SELL
        self._stage(side, close, opposite_open=position_side is not None)

    def _advance(self, bar: Bar, *, trade: bool) -> EmaRoundBreakoutSignal | None:
        del trade
        return self.model.update(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _position_side(self) -> str | None:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "SHORT"
        return None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average fill; restart-safe (read from cache)."""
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
        # Compare scaled by 100 so an exact touch of the percent level is not missed.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.model.reset()
        self._exit_pending = False
        self._deferred_entry = None
