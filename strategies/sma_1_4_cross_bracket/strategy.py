from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma-1-4-cross-bracket"


class Sma14CrossBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    slow_length: PositiveInt = 4
    stop_loss_pct: PositiveFloat = 0.19
    take_profit_pct: PositiveFloat = 0.17
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Sma14CrossBracket(Strategy):
    """Close vs SMA(4) crossover flip with percent brackets.

    FMZ index 3577 (基于简单双均线反转策略Double-Moving-Average-Reversal-Strategy.md).
    Executable Pine: ``crossover(sma(close,1), sma(close,4))`` long,
    ``crossunder`` short, with ``strategy.exit`` brackets. Pine absolute offsets
    170/150 USDT become ``stop_loss_pct`` / ``take_profit_pct`` (0.19% / 0.17%).
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing replaces
    ``notional_fraction`` of the account balance; signal flips close reduce-only first
    and open only once flat; the entry-fixed percent brackets are kept, rebuilt from the
    average fill after a restart, and the stop latches reduce-only closes.
    """

    def __init__(self, config: Sma14CrossBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._pending_reversal = 0
        self._last_close: float | None = None
        self._slow = SimpleMovingAverage(int(config.slow_length))
        self._prev_close: float | None = None
        self._prev_slow: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        long_sig, short_sig = self._advance(bar, trade=True)
        self._last_close = close
        side = self._current_side()
        # Risk exit runs before indicator readiness and pending-order checks.
        if self._exit_pending:
            self._latch_exit(side)
            return
        if side != 0:
            if not self._ensure_brackets(side):
                self._latch_exit(side)
                return
            if side == 1:
                stop_hit = low <= self._stop_price
                tp_hit = high >= self._take_profit_price
            else:
                stop_hit = high >= self._stop_price
                tp_hit = low <= self._take_profit_price
            if stop_hit:
                self._latch_exit(side)
                return
            if tp_hit:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()
                return
        if long_sig is None or self._has_pending():
            return
        if long_sig and side != 1:
            self._reverse_to(1, side, close)
        elif short_sig and side != -1:
            self._reverse_to(-1, side, close)

    def _ensure_brackets(self, side: int) -> bool:
        """Entry-fixed brackets; rebuilt from the average fill for a restarted position."""
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            average_entry = self._average_entry()
            if average_entry is None:
                return False
            self._arm_brackets(side, average_entry)
        return True

    def _arm_brackets(self, side: int, reference: float) -> None:
        sl = float(self.config.stop_loss_pct) / 100.0
        tp = float(self.config.take_profit_pct) / 100.0
        if side == 1:
            self._stop_price = reference * (1.0 - sl)
            self._take_profit_price = reference * (1.0 + tp)
        else:
            self._stop_price = reference * (1.0 + sl)
            self._take_profit_price = reference * (1.0 - tp)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool | None, bool | None]:
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_slow = self._prev_slow
        self._slow.update_raw(close)
        if not self._slow.initialized:
            return None, None
        slow_val = float(self._slow.value)
        long_sig = short_sig = False
        if trade and prev_close is not None and prev_slow is not None:
            long_sig = prev_close <= prev_slow and close > slow_val
            short_sig = prev_close >= prev_slow and close < slow_val
        self._prev_close = close
        self._prev_slow = slow_val
        if not trade:
            return None, None
        return long_sig, short_sig

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return float(positions[0].avg_px_open) if positions else None

    def _latch_exit(self, side: int) -> None:
        """Cancel orders and keep closing until actually flat with nothing pending."""
        self._exit_pending = True
        self._pending_reversal = 0
        self.cancel_all_orders(self.config.instrument_id)
        if side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _reverse_to(self, target: int, side: int, price: float) -> None:
        if side != 0:
            # Close-then-open: the replacement is sized only once the account is flat.
            self._pending_reversal = target
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._pending_reversal = 0
        self._submit_entry(target, price)

    def on_position_closed(self, event) -> None:
        self._clear_brackets()
        target = self._pending_reversal
        if target == 0 or self._exit_pending or self._last_close is None:
            return
        if self._current_side() != 0 or self._has_pending():
            return
        self._pending_reversal = 0
        self._submit_entry(target, self._last_close)

    def _submit_entry(self, target: int, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
                quantity=quantity,
                reduce_only=False,
            ),
        )
        self._arm_brackets(target, price)

    def _quantity(self, price: float):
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
        self._pending_reversal = 0
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._slow.reset()
        self._prev_close = None
        self._prev_slow = None
        self._clear_brackets()
        self._exit_pending = False
        self._pending_reversal = 0
        self._last_close = None
