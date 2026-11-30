from __future__ import annotations

from datetime import timedelta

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


STRATEGY_SLUG = "prior-bar-pivot-atr-bracket-flip"


class PriorBarPivotAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 14
    atr_stop_mult: PositiveFloat = 2.0
    atr_target_mult: PositiveFloat = 3.0
    spread_pips: float = 0.5
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class PriorBarPivotAtrBracketFlip(Strategy):
    """Prior-bar pivot line touch entries with ATR bracket exits.

    FMZ index 4662 (支撑阻力策略结合动态风险管理系统-Support-and-Resistance-Strategy-with-Dynamic-Risk-Management-System.md).
    Executable Pine uses ``high[1]+low[1]+close[1]/3`` (Pine precedence, not classic pivot)
    for both support and resistance; long when ``low <= pivot``, short when ``high >= pivot``;
    bracket stop ``close +/- 2*ATR`` and target ``close +/- 3*ATR`` with spread offset.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Changelog 2026-08-19: same-bar long+short signals now use sequential Pine ``if``
    blocks so a short can flip after a long when the bar spans the pivot line.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction`` that stood in for Pine capital/leverage sizing). The bracket is
    fixed from the signal close and ATR only after an entry is actually submitted. When both
    signals fire on one bar the Pine sequence ends short, so the short is the target. A
    signal against an open position closes reduce-only first and opens only in
    ``on_position_closed`` once flat with nothing pending (the port closed and opened in the
    same bar). A bracket touch, a position without recorded bracket state (e.g. after a
    restart, the entry ATR is unknown) or a net position without a strategy position record
    cancels orders and latches reduce-only closes until flat with nothing pending; no entry
    on that path.
    """

    def __init__(self, config: PriorBarPivotAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.atr_stop_mult < 0.1 or config.atr_target_mult < 0.1:
            raise ValueError("atr_stop_mult and atr_target_mult must be at least 0.1")
        if config.spread_pips < 0.0:
            raise ValueError("spread_pips must be non-negative")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self._prev_atr: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float, float] | None = None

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
        high = bar.high.as_double()
        low = bar.low.as_double()
        long_sig, short_sig, close, atr = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._bracket_hit(high, low, is_long=is_long)
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if long_sig is None or self._has_pending():
            return

        spread_adj = float(self.config.spread_pips) / 10.0
        stop_mult = float(self.config.atr_stop_mult)
        target_mult = float(self.config.atr_target_mult)

        # Pine runs the long block then the short block; both on one bar ends short.
        if short_sig and not is_short:
            entry = (OrderSide.SELL, close, close + atr * stop_mult + spread_adj,
                     close - (atr * target_mult - spread_adj))
        elif long_sig and not short_sig and not is_long:
            entry = (OrderSide.BUY, close, close - (atr * stop_mult + spread_adj),
                     close + atr * target_mult - spread_adj)
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = entry
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(*entry)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._stop_price = self._take_profit_price = 0.0
        if self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(*entry)

    def _open(self, side: OrderSide, price: float, stop: float, target: float) -> None:
        if self._enter(side, price):
            self._stop_price = stop
            self._take_profit_price = target

    def _advance(
        self, bar: Bar, *, trade: bool
    ) -> tuple[bool | None, bool | None, float, float]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        pivot: float | None = None
        if self._prev_high is not None and self._prev_low is not None and self._prev_close is not None:
            pivot = self._prev_high + self._prev_low + self._prev_close / 3.0

        atr = self._update_atr(high, low, close)
        self._prev_high = high
        self._prev_low = low
        self._prev_close = close

        if pivot is None or atr is None or not trade:
            return None, None, close, atr or 0.0

        long_sig = low <= pivot
        short_sig = high >= pivot
        return long_sig, short_sig, close, atr

    def _update_atr(self, high: float, low: float, close: float) -> float | None:
        if self._prev_close is None:
            return None
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        period = int(self.config.atr_period)
        if self._prev_atr is None:
            self._prev_atr = tr
        else:
            self._prev_atr = (self._prev_atr * (period - 1) + tr) / period
        return self._prev_atr

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            # No strategy position record or no recorded bracket (e.g. after a restart):
            # exit rather than hold unprotected.
            return True
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
        self._prev_high = None
        self._prev_low = None
        self._prev_close = None
        self._prev_atr = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
