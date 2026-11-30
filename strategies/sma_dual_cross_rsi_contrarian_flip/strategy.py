from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma-dual-cross-rsi-contrarian-flip"


class SmaDualCrossRsiContrarianFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 9
    mid_length: PositiveInt = 21
    slow_fast_length: PositiveInt = 25
    slow_length: PositiveInt = 99
    rsi_length: PositiveInt = 14
    rsi_oversold: PositiveFloat = 30.0
    rsi_overbought: PositiveFloat = 70.0
    warmup_days: PositiveInt = 150
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SmaDualCrossRsiContrarianFlip(Strategy):
    """Dual SMA cross pairs with contrarian RSI entries and cross exits.

    FMZ index 5026 (移动平均线与RSI综合交易策略-Moving-Average-and-RSI-Comprehensive-
    Trading-Strategy.md). Pine uses four SMAs (9/21 and 25/99): short-pair contrarian
    entries (cross up + RSI>70 short; cross down + RSI<30 long) with cross closes;
    long-pair mirrored (cross up + RSI>70 long; cross down + RSI<30 short). RSI on
    Pine 0–100 scale. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). A
    reversal closes reduce-only first and opens the new side only in
    ``on_position_closed`` once the account is flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry, then latches until flat
    with nothing pending.
    """

    _SHORT_PAIR_SHORT = "Venda Curta"
    _SHORT_PAIR_LONG = "Compra Curta"
    _LONG_PAIR_LONG = "Compra Forte"
    _LONG_PAIR_SHORT = "Venda Forte"

    def __init__(self, config: SmaDualCrossRsiContrarianFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._avg1 = SimpleMovingAverage(int(config.fast_length))
        self._avg2 = SimpleMovingAverage(int(config.mid_length))
        self._avg3 = SimpleMovingAverage(int(config.slow_fast_length))
        self._avg4 = SimpleMovingAverage(int(config.slow_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._prev_avg1: float | None = None
        self._prev_avg2: float | None = None
        self._prev_avg3: float | None = None
        self._prev_avg4: float | None = None
        self._entry_id: str | None = None
        self._target_side: int = 0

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
            self._advance(data.close.as_double(), trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._signals(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None:
            return
        exiting = (is_long and signals["exit_long"]) or (is_short and signals["exit_short"])
        side = None
        if signals["long"] and not is_long:
            side = OrderSide.BUY
        elif signals["short"] and not is_short:
            side = OrderSide.SELL
        if exiting or (side is not None and in_position):
            # Close reduce-only first; a new side opens only once actually flat.
            if side is not None and not self._has_pending():
                self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        if side is None or self._has_pending():
            return
        self._enter(side, close)

    def _signals(self, bar: Bar) -> dict[str, bool] | None:
        target = self._advance(bar.close.as_double(), trade=True)
        if target is None:
            return None
        return {"long": target > 0, "short": target < 0,
                "exit_long": target == 0, "exit_short": target == 0}

    def _advance(self, close: float, *, trade: bool) -> int | None:
        prev1 = self._prev_avg1
        prev2 = self._prev_avg2
        prev3 = self._prev_avg3
        prev4 = self._prev_avg4
        self._avg1.update_raw(close)
        self._avg2.update_raw(close)
        self._avg3.update_raw(close)
        self._avg4.update_raw(close)
        self._rsi.update_raw(close)

        initialized = (
            self._avg1.initialized
            and self._avg2.initialized
            and self._avg3.initialized
            and self._avg4.initialized
            and self._rsi.initialized
        )
        if initialized:
            self._prev_avg1 = float(self._avg1.value)
            self._prev_avg2 = float(self._avg2.value)
            self._prev_avg3 = float(self._avg3.value)
            self._prev_avg4 = float(self._avg4.value)

        if not trade or not initialized or None in (prev1, prev2, prev3, prev4):
            return None

        avg1 = float(self._avg1.value)
        avg2 = float(self._avg2.value)
        avg3 = float(self._avg3.value)
        avg4 = float(self._avg4.value)
        rsi = float(self._rsi.value) * 100.0
        oversold = float(self.config.rsi_oversold)
        overbought = float(self.config.rsi_overbought)

        cross_9_21_up = prev1 <= prev2 and avg1 > avg2
        cross_9_21_down = prev1 >= prev2 and avg1 < avg2
        cross_25_99_up = prev3 <= prev4 and avg3 > avg4
        cross_25_99_down = prev3 >= prev4 and avg3 < avg4

        entry_id = self._entry_id
        target = self._target_side

        if cross_9_21_up and rsi > overbought:
            entry_id = self._SHORT_PAIR_SHORT
            target = -1
        if cross_9_21_down and rsi < oversold:
            entry_id = self._SHORT_PAIR_LONG
            target = 1
        if cross_9_21_up and entry_id == self._SHORT_PAIR_LONG:
            entry_id = None
            target = 0
        if cross_9_21_down and entry_id == self._SHORT_PAIR_SHORT:
            entry_id = None
            target = 0
        if cross_25_99_up and rsi > overbought:
            entry_id = self._LONG_PAIR_LONG
            target = 1
        if cross_25_99_down and rsi < oversold:
            entry_id = self._LONG_PAIR_SHORT
            target = -1
        if cross_25_99_up and entry_id == self._LONG_PAIR_SHORT:
            entry_id = None
            target = 0
        if cross_25_99_down and entry_id == self._LONG_PAIR_LONG:
            entry_id = None
            target = 0

        self._entry_id = entry_id
        self._target_side = target
        return target

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= entry * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= entry * (100.0 + pct)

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
        self._avg1.reset()
        self._avg2.reset()
        self._avg3.reset()
        self._avg4.reset()
        self._rsi.reset()
        self._prev_avg1 = None
        self._prev_avg2 = None
        self._prev_avg3 = None
        self._prev_avg4 = None
        self._entry_id = None
        self._target_side = 0
        self._exit_pending = False
        self._deferred_entry = None
