from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "prev-day-high-gap-stop-bracket-long"


class PrevDayHighGapStopBracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    gap_pct: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 3.0
    take_profit_pct: PositiveFloat = 9.0
    trail_activate_pct: PositiveFloat = 2.0
    trail_offset_pct: PositiveFloat = 1.0
    use_trailing_stop: bool = True
    warmup_days: PositiveInt = 45
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class PrevDayHighGapStopBracketLong(Strategy):
    """Prior-session high buy-stop with percent bracket and optional trail.

    FMZ index 5116 (突破昨日最高价策略Yesterdays-High-Breakout-Strategy.md).
    Executable Pine arms a buy stop at ``high_daily1 + gap%`` while ``close <
    high_daily1``; default ROC filter off. Brackets use 3% stop / 9% take-profit;
    trailing ratchets after a 2% gain with 1% offset. Long only. Source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. Session boundaries use UTC calendar
    days; ``close_ema`` exit default off. Managed ``order_fraction`` sizing replaces equity pct.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and exposure gate; the source
    stop/trail latches until flat; after a restart the bracket is rebuilt from the actual
    average entry.
    """

    def __init__(self, config: PrevDayHighGapStopBracketLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not 0.1 <= config.trail_offset_pct < 100.0:
            raise ValueError("trail_offset_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self.signal_bar_type = config.bar_type
        self._session_date: date | None = None
        self._prev_session_high: float | None = None
        self._session_high = 0.0
        self._session_low = 0.0
        self._pending_stop: float | None = None
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._trail_active = False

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
        state = self._advance(bar, trade=True)
        if self._risk_exit(bar):
            return
        if state is None:
            return

        high = bar.high.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)

        if is_long and high >= self._take_profit_price:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_trade()
            return

        if self._has_pending():
            return

        if not is_long and self._pending_stop is not None and high >= self._pending_stop:
            if self._enter(close):
                self._arm_bracket(close)
            self._pending_stop = None
            return

        if (
            not is_long
            and state["prev_session_high"] is not None
            and close < state["prev_session_high"]
        ):
            gap = float(self.config.gap_pct) / 100.0
            self._pending_stop = state["prev_session_high"] * (1.0 + gap)

    def _arm_bracket(self, entry: float) -> None:
        sl = float(self.config.stop_loss_pct) / 100.0
        tp = float(self.config.take_profit_pct) / 100.0
        self._entry_price = entry
        self._stop_price = entry * (1.0 - sl)
        self._take_profit_price = entry * (1.0 + tp)
        self._trail_active = False

    def _advance(self, bar: Bar, *, trade: bool) -> dict | None:
        bar_date = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc).date()
        high = bar.high.as_double()
        low = bar.low.as_double()

        prev_session_high = self._prev_session_high
        if self._session_date is not None and bar_date != self._session_date:
            self._prev_session_high = self._session_high
            prev_session_high = self._prev_session_high
            self._session_high = high
            self._session_low = low
        elif self._session_date is None:
            self._session_high = high
            self._session_low = low
        else:
            self._session_high = max(self._session_high, high)
            self._session_low = min(self._session_low, low)

        self._session_date = bar_date
        if not trade or prev_session_high is None:
            return None
        return {"prev_session_high": prev_session_high}

    def _clear_trade(self) -> None:
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._trail_active = False
        self._pending_stop = None

    def _is_in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )

    def _risk_exit(self, bar: Bar) -> bool:
        """Run the source stop/trail and exit latch; True while the exit is still in progress."""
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
        self._clear_trade()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Source percent stop with optional trail, rebuilt from avg_px_open after a restart."""
        if not is_long:
            # Long-only strategy: a short net position is closed.
            return True
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._entry_price <= 0.0 or self._stop_price <= 0.0:
            entry = float(positions[0].avg_px_open)
            if entry <= 0.0:
                return True
            self._arm_bracket(entry)
        if bool(self.config.use_trailing_stop):
            activate = float(self.config.trail_activate_pct) / 100.0
            offset = float(self.config.trail_offset_pct) / 100.0
            if not self._trail_active and high >= self._entry_price * (1.0 + activate):
                self._trail_active = True
            if self._trail_active:
                trail_stop = high * (1.0 - offset)
                if trail_stop > self._stop_price:
                    self._stop_price = trail_stop
        return low <= self._stop_price

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        return True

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._session_date = None
        self._prev_session_high = None
        self._session_high = 0.0
        self._session_low = 0.0
        self._clear_trade()
