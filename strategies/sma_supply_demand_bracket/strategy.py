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
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma-supply-demand-bracket"


class SmaSupplyDemandBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_length: PositiveInt = 9
    long_length: PositiveInt = 21
    zone_lookback: PositiveInt = 50
    zone_strength: PositiveInt = 2
    stop_loss_pct: PositiveFloat = 0.01
    take_profit_pct: PositiveFloat = 0.02
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SmaSupplyDemandBracket(Strategy):
    """SMA crossover near supply/demand zones with percent brackets.

    FMZ index 3545 (基于移动平均线和供需区域的动态风险管理交易系统-Moving-Average-Based-Supply-Demand-Zone-Trading-System-with-Dynamic-Risk-Management.md).
    Executable Pine: SMA(9)/SMA(21) cross filtered by rolling demand/supply pivots;
    bracket stop 1% and take-profit 2% from entry. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``. Managed ``order_fraction`` sizing replaces Pine sizing.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). A
    reversal closes reduce-only first and opens the new side (with its bracket from the
    signal close) only in ``on_position_closed`` once flat with nothing pending. The
    source percent bracket stop is the loss exit; after a restart without bracket state it
    is rebuilt from the actual average entry, and a position without a strategy position
    record is closed. Every exit cancels open orders and latches reduce-only closes until
    flat with nothing pending.
    """

    def __init__(self, config: SmaSupplyDemandBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.0001 <= config.stop_loss_pct <= 0.5:
            raise ValueError("stop_loss_pct must be between 0.0001 and 0.5")
        if config.short_length >= config.long_length:
            raise ValueError("short_length must be less than long_length")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._entry_bracket: tuple[float, float] | None = None
        self._short = SimpleMovingAverage(int(config.short_length))
        self._long = SimpleMovingAverage(int(config.long_length))
        self._prev_short: float | None = None
        self._prev_long: float | None = None
        max_len = int(config.zone_lookback) + int(config.zone_strength) + 2
        self._highs: deque[float] = deque(maxlen=max_len)
        self._lows: deque[float] = deque(maxlen=max_len)
        self._opens: deque[float] = deque(maxlen=max_len)
        self._closes: deque[float] = deque(maxlen=max_len)
        self._demand_zone = 0.0
        self._supply_zone = 0.0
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
        signals = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if in_position and self._stop_price <= 0.0 and not self._restore_bracket(is_long=is_long):
            # Net position without a strategy position record: exit rather than hold unprotected.
            self._clear_bracket()
            self._latch_exit(True)
            return
        if signals is None:
            return
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()

        if in_position:
            if is_long:
                stop_hit = self._stop_price > 0.0 and low <= self._stop_price
                tp_hit = self._take_profit_price > 0.0 and high >= self._take_profit_price
            else:
                stop_hit = self._stop_price > 0.0 and high >= self._stop_price
                tp_hit = self._take_profit_price > 0.0 and low <= self._take_profit_price
            if stop_hit or tp_hit:
                self._clear_bracket()
                self._latch_exit(True)
                return

        if self._has_pending():
            return
        long_sig, short_sig = signals
        side = None
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        self._entry_bracket = self._bracket_levels(side, close, high, low)
        if in_position:
            # Close reduce-only first; the new side opens only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        self._open(side, close)

    def _open(self, side: OrderSide, close: float) -> None:
        """Source entry: order plus the bracket computed on the signal bar."""
        self._enter(side, close)
        if self._entry_bracket is not None:
            self._stop_price, self._take_profit_price = self._entry_bracket
            self._entry_bracket = None

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._opens.append(open_)
        self._closes.append(close)

        strength = int(self.config.zone_strength)
        lookback = int(self.config.zone_lookback)
        if len(self._lows) > strength and len(self._lows) >= lookback:
            lows = list(self._lows)
            pivot_low = lows[-(strength + 1)]
            if min(lows[-lookback:]) == pivot_low:
                pivot_close = self._closes[-(strength + 1)]
                pivot_open = self._opens[-(strength + 1)]
                if pivot_close > pivot_open:
                    self._demand_zone = pivot_low

        if len(self._highs) > strength and len(self._highs) >= lookback:
            highs = list(self._highs)
            pivot_high = highs[-(strength + 1)]
            if max(highs[-lookback:]) == pivot_high:
                pivot_close = self._closes[-(strength + 1)]
                pivot_open = self._opens[-(strength + 1)]
                if pivot_close < pivot_open:
                    self._supply_zone = pivot_high

        prev_short = self._prev_short
        prev_long = self._prev_long
        self._short.update_raw(close)
        self._long.update_raw(close)

        long_sig = short_sig = False
        if trade and self._short.initialized and self._long.initialized:
            short_val = float(self._short.value)
            long_val = float(self._long.value)
            if prev_short is not None and prev_long is not None:
                near_demand = (
                    self._demand_zone > 0.0 and close <= self._demand_zone * 1.01
                )
                near_supply = (
                    self._supply_zone > 0.0 and close >= self._supply_zone * 0.99
                )
                long_sig = prev_short <= prev_long and short_val > long_val and near_demand
                short_sig = prev_short >= prev_long and short_val < long_val and near_supply
            self._prev_short = short_val
            self._prev_long = long_val
        return long_sig, short_sig

    def _bracket_levels(self, side: OrderSide, close: float, high: float, low: float) -> tuple[float, float]:
        """Source percent bracket from the entry reference price."""
        del high, low
        sl = float(self.config.stop_loss_pct)
        tp = float(self.config.take_profit_pct)
        if side == OrderSide.BUY:
            return close * (1.0 - sl), close * (1.0 + tp)
        return close * (1.0 + sl), close * (1.0 - tp)

    def _restore_bracket(self, *, is_long: bool) -> bool:
        """Rebuild the bracket from the actual average entry after a restart."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        entry = float(positions[0].avg_px_open) if positions else 0.0
        if entry <= 0.0:
            return False
        side = OrderSide.BUY if is_long else OrderSide.SELL
        self._stop_price, self._take_profit_price = self._bracket_levels(side, entry, entry, entry)
        return True

    def _clear_bracket(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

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
        self._short.reset()
        self._long.reset()
        self._prev_short = None
        self._prev_long = None
        self._highs.clear()
        self._lows.clear()
        self._opens.clear()
        self._closes.clear()
        self._demand_zone = 0.0
        self._supply_zone = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
        self._entry_bracket = None
