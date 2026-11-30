from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "smma-stack-ma200-bracket-flip"


class _SmmaState:
    def __init__(self, length: int) -> None:
        self.length = length
        self._closes: deque[float] = deque(maxlen=length + 2)
        self.value: float | None = None

    def update(self, price: float) -> None:
        self._closes.append(price)
        if len(self._closes) < self.length:
            return
        if self.value is None:
            window = list(self._closes)[-self.length :]
            self.value = sum(window) / float(self.length)
            return
        self.value = (self.value * (self.length - 1) + price) / float(self.length)


class SmmaStackMa200BracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    smma1_length: PositiveInt = 3
    smma2_length: PositiveInt = 6
    smma3_length: PositiveInt = 9
    smma4_length: PositiveInt = 50
    ema_length: PositiveInt = 200
    take_profit_pct: PositiveFloat = 0.003
    stop_loss_pct: PositiveFloat = 0.003
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SmmaStackMa200BracketFlip(Strategy):
    """SMMA stack above EMA200 with fixed-percent bracket exits.

    FMZ index 5485 (Cross-Period-Breakthrough-System.md). Long when close clears
    the SMMA(3/6/9/50) ladder stacked above EMA200; short mirrored. Pine tp/sl
    ``300`` points converted to ``0.003`` pct for BTC-scale perps. London session
    gate omitted for 24/7 crypto. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). The
    fractional stop and take-profit are measured from the actual average entry instead of
    the signal close (restart-safe); a stop hit latches (cancel orders, keep closing
    reduce-only until flat with nothing pending, no entry on that path) and a position
    without a strategy record is closed the same way. A reversal closes reduce-only first
    and opens the new side only in ``on_position_closed`` once flat with nothing pending.
    """

    def __init__(self, config: SmmaStackMa200BracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.0001 <= config.stop_loss_pct <= 0.5:
            raise ValueError("stop_loss_pct must be between 0.0001 and 0.5")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._smma1 = _SmmaState(int(config.smma1_length))
        self._smma2 = _SmmaState(int(config.smma2_length))
        self._smma3 = _SmmaState(int(config.smma3_length))
        self._smma4 = _SmmaState(int(config.smma4_length))
        self._ema200 = ExponentialMovingAverage(int(config.ema_length))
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short

        take_profit = in_position and not self._exit_pending and self._take_profit_hit(
            high, low, is_long=is_long,
        )
        if take_profit:
            self.close_all_positions(iid, reduce_only=True)
            return
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if self._has_pending():
            return

        signals = self._advance(bar, trade=True)
        if signals is None:
            return

        side = None
        if signals["long"] and self.config.allow_long and not is_long:
            side = OrderSide.BUY
        elif signals["short"] and self.config.allow_short and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if is_long or is_short:
            # Close reduce-only first; the new side opens only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        self._enter(side, close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        hl2 = (bar.high.as_double() + bar.low.as_double()) / 2.0
        close = bar.close.as_double()
        self._smma1.update(hl2)
        self._smma2.update(hl2)
        self._smma3.update(hl2)
        self._smma4.update(close)
        self._ema200.update_raw(close)

        smma1 = self._smma1.value
        smma2 = self._smma2.value
        smma3 = self._smma3.value
        smma4 = self._smma4.value
        if (
            smma1 is None
            or smma2 is None
            or smma3 is None
            or smma4 is None
            or not self._ema200.initialized
        ):
            return None

        ema200 = float(self._ema200.value)
        long_cond = (
            close > ema200
            and close > smma4
            and close > smma3
            and close > smma2
            and close > smma1
            and smma1 > smma2 > smma3 > smma4 > ema200
        )
        short_cond = (
            close < ema200
            and close < smma4
            and close < smma3
            and close < smma2
            and close < smma1
            and smma1 < smma2 < smma3 < smma4 < ema200
        )
        if not trade:
            return None
        return {"long": long_cond, "short": short_cond}

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Fractional stop from the actual average fill; restart-safe (no local state)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        sl = float(self.config.stop_loss_pct)
        if is_long:
            return low <= entry * (1.0 - sl)
        return high >= entry * (1.0 + sl)

    def _take_profit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Fractional take-profit from the actual average fill."""
        entry = self._entry_price()
        if entry is None:
            return False
        tp = float(self.config.take_profit_pct)
        if is_long:
            return high >= entry * (1.0 + tp)
        return low <= entry * (1.0 - tp)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
