from __future__ import annotations

from datetime import datetime, timedelta, timezone

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ict-session-judas-bracket-flip"


class IctSessionJudasBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stop_ticks: PositiveInt = 10
    profit_ticks: PositiveInt = 20
    asia_profit_ticks: PositiveInt = 15
    london_buy_profit_ticks: PositiveInt = 20
    london_buy_stop_ticks: PositiveInt = 10
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class IctSessionJudasBracketFlip(Strategy):
    """ICT multi-session Judas swing short with London close long and Asia short.

    FMZ index 4021 (Multi-Session-Price-Action-Institutional-Trading-Strategy-ICT-Based-Intraday-Short-System.md).
    Executable Pine: NY Judas short after London high sweep; London close long below London low;
    Asia short above Asia high. Session clocks use Pine literal hours as UTC (02:00 London,
    08:20 NY open, 16:00 end, 19:00 Asia). Brackets use instrument tick offsets matching
    ``syminfo.mintick`` multiples in Pine. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Managed runtime (Strategy Refactor V3): each opening order targets
    ``initial_capital * leverage * order_fraction`` through the shared
    ``capital_fraction_decision`` with the Runtime exposure snapshot. A bracket
    hit latches a reduce-only exit until flat with nothing pending; an open
    position without recorded brackets (restart) rebuilds them from the actual
    average fill with the preset tick distances. Opposite signals close
    reduce-only first and open the new side only once flat.
    """

    def __init__(self, config: IctSessionJudasBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._day_key: tuple[int, int, int] | None = None
        self._london_high = 0.0
        self._london_low = 0.0
        self._ny_high = 0.0
        self._ny_low = 0.0
        self._asia_high = 0.0
        self._asia_low = 0.0
        self._tp_price = 0.0
        self._stop_price = 0.0
        self._side: str = "flat"
        self._exit_pending = False
        self._pending_entry: tuple[int, float, float] | None = None
        self._last_close: float | None = None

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
        signals = self._advance(bar, trade=True)
        if signals is None:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._last_close = close
        side = self._current_side()
        if side != 0 and self._side != ("long" if side == 1 else "short"):
            # Restart or unrecorded position: rebuild brackets from the actual fill.
            if not self._rebuild_brackets(side):
                self._latch_risk_exit(side)
                return
        # Bracket exits run before the pending-order check and latch until flat.
        if self._exit_pending or (side != 0 and self._bracket_hit(high=high, low=low, long=side == 1)):
            self._latch_risk_exit(side)
            if self._exit_pending:
                return
            side = 0
        if side != 0:
            self._pending_entry = None
        if self._has_pending():
            return

        tick = float(self.instrument.price_increment)
        entry: tuple[int, float, float] | None = None
        if signals["judas_short"] and side != -1:
            entry = (
                -1,
                high + int(self.config.stop_ticks) * tick,
                low - int(self.config.profit_ticks) * tick,
            )
        elif signals["london_long"] and side != 1:
            entry = (
                1,
                low - int(self.config.london_buy_stop_ticks) * tick,
                close + int(self.config.london_buy_profit_ticks) * tick,
            )
        elif signals["asia_short"] and side != -1:
            entry = (
                -1,
                high + int(self.config.stop_ticks) * tick,
                close - int(self.config.asia_profit_ticks) * tick,
            )
        if entry is None:
            return
        if side != 0:
            # Close-then-open: the new side is sized only once the account is flat.
            self._pending_entry = entry
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(entry, close)

    def _open(self, entry: tuple[int, float, float], price: float) -> None:
        target, stop_price, tp_price = entry
        if self._enter(OrderSide.BUY if target == 1 else OrderSide.SELL, price):
            self._stop_price = stop_price
            self._tp_price = tp_price
            self._side = "long" if target == 1 else "short"

    def on_position_closed(self, event) -> None:
        """Open the pending opposite entry once the reduce-only close has flattened the account."""
        entry = self._pending_entry
        if entry is None or self._exit_pending or self._last_close is None:
            return
        if self._current_side() != 0 or self._has_pending():
            return
        self._pending_entry = None
        self._reset_brackets()
        self._open(entry, self._last_close)

    def _latch_risk_exit(self, side: int) -> None:
        """Cancel orders and keep closing reduce-only until flat with nothing pending."""
        self._exit_pending = True
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False
            self._reset_brackets()

    def _rebuild_brackets(self, side: int) -> bool:
        """Rebuild the preset tick brackets around the actual average fill price."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        average = float(positions[0].avg_px_open)
        if average <= 0.0:
            return False
        tick = float(self.instrument.price_increment)
        if side == 1:
            self._stop_price = average - int(self.config.london_buy_stop_ticks) * tick
            self._tp_price = average + int(self.config.london_buy_profit_ticks) * tick
            self._side = "long"
        else:
            self._stop_price = average + int(self.config.stop_ticks) * tick
            self._tp_price = average - int(self.config.profit_ticks) * tick
            self._side = "short"
        return True

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _minutes(self, dt: datetime) -> int:
        return dt.hour * 60 + dt.minute

    def _in_asia(self, minutes: int) -> bool:
        return minutes >= 19 * 60 or minutes < 2 * 60

    def _in_london(self, minutes: int) -> bool:
        return 2 * 60 <= minutes < 8 * 60 + 20

    def _in_ny(self, minutes: int) -> bool:
        return 8 * 60 + 20 <= minutes < 16 * 60

    def _in_london_close(self, minutes: int) -> bool:
        return 10 * 60 + 30 <= minutes <= 13 * 60

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        dt = datetime.fromtimestamp(bar.ts_event / 1e9, tz=timezone.utc)
        day_key = (dt.year, dt.month, dt.day)
        high = bar.high.as_double()
        low = bar.low.as_double()
        open_ = bar.open.as_double()
        close = bar.close.as_double()
        minutes = self._minutes(dt)

        if self._day_key != day_key:
            self._day_key = day_key
            self._london_high = high
            self._london_low = low
            self._ny_high = high
            self._ny_low = low
            self._asia_high = high
            self._asia_low = low

        if self._in_london(minutes):
            self._london_high = max(self._london_high, high)
            self._london_low = min(self._london_low, low)
        if self._in_ny(minutes):
            self._ny_high = max(self._ny_high, high)
            self._ny_low = min(self._ny_low, low)
        if self._in_asia(minutes):
            self._asia_high = max(self._asia_high, high)
            self._asia_low = min(self._asia_low, low)

        if not trade:
            return None

        judas_swing = high >= self._london_high and self._in_ny(minutes)
        judas_short = judas_swing and close < open_
        london_long = self._in_london_close(minutes) and close < self._london_low
        asia_short = self._in_asia(minutes) and close > self._asia_high
        return {
            "judas_short": judas_short,
            "london_long": london_long,
            "asia_short": asia_short,
        }

    def _bracket_hit(self, *, high: float, low: float, long: bool) -> bool:
        if self._side == "flat":
            return False
        if long:
            return low <= self._stop_price or high >= self._tp_price
        return high >= self._stop_price or low <= self._tp_price

    def _reset_brackets(self) -> None:
        self._side = "flat"
        self._tp_price = 0.0
        self._stop_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        qty = self._qty(price)
        if qty is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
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
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._day_key = None
        self._reset_brackets()
        self._exit_pending = False
        self._pending_entry = None
        self._last_close = None
