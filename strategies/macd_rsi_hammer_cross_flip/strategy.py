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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "macd-rsi-hammer-cross-flip"


class _WilderRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value = 0.0
        self._pending: list[float] = []
        self._ready = False

    def update(self, src: float) -> float | None:
        if not self._ready:
            self._pending.append(src)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            self._ready = True
            return self.value
        self.value = ((self.length - 1) * self.value + src) / self.length
        return self.value


class MacdRsiHammerCrossFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    rsi_upper_line: PositiveFloat = 65.0
    rsi_lower_line: PositiveFloat = 35.0
    directional_pbar_pct: PositiveFloat = 66.0
    reversal_pbar_pct: PositiveFloat = 72.0
    reversal_pin_lookback: PositiveInt = 6
    min_body_factor: PositiveFloat = 3.0
    take_profit_offset: PositiveFloat = 15.0
    stop_loss_offset: PositiveFloat = 1.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MacdRsiHammerCrossFlip(Strategy):
    """RSI threshold cross entries with hammer pattern exits and price-offset brackets.

    FMZ index 4025 (Multi-Timeframe-MACD-Moving-Average-Trading-Strategy.md).
    Pine JC_MacD_RSI_Candle_Strat: ``enterLong=res_crossUp``, ``enterShort=res_crossDn``,
    ``exitLong=pIHammer``, ``exitShort=pHammer``. Signal bars use ``2-HOUR-LAST-EXTERNAL``
    (config override of Pine default ``resCustom='1'``; FMZ backtest header ``period: 3h``).
    MACD SMA plots omitted. Brackets: Pine ``inpTakeProfit=1500`` / ``inpStopLoss=100`` with
    alert divisor 100 → entry ``±15.0`` / ``∓1.0`` quote-currency offset (not percent).
    2026-08-18: fix bracket scale; move signal TF from 1m to 2h.

    Strategy Refactor V3: opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). An opposite entry signal closes reduce-only
    first and opens only in ``on_position_closed`` once flat with nothing pending;
    brackets are set only for a submitted entry. After a restart without bracket state
    the offsets are rebuilt from the actual average entry; a net position without a
    strategy position record is closed. Bracket exits latch until flat with nothing
    pending.
    """

    def __init__(self, config: MacdRsiHammerCrossFlipConfig) -> None:
        super().__init__(config)
        if config.stop_loss_offset < 0.01:
            raise ValueError("stop_loss_offset must be at least 0.01")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._up = _WilderRma(int(config.rsi_length))
        self._down = _WilderRma(int(config.rsi_length))
        self._prev_close: float | None = None
        self._prev_rsi: float | None = None
        self._ohlc: deque[tuple[float, float, float, float]] = deque(maxlen=10)
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if risk_hit:
            self._clear_brackets()
        signals = self._advance(bar, trade=True)
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None:
            return
        enter_long, enter_short, exit_long, exit_short = signals

        if (exit_long and is_long) or (exit_short and is_short):
            # Source hammer exit; the submitted close is pending, so no entry this bar.
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_brackets()
            return

        if self._has_pending():
            return

        close = bar.close.as_double()
        if enter_long and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._open(OrderSide.BUY, close)
        elif enter_short and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._open(OrderSide.SELL, close)

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            # Restart without bracket state: rebuild the offsets from the actual entry.
            entry = float(positions[0].avg_px_open)
            if entry <= 0.0:
                return True
            self._set_brackets(long=is_long, entry=entry)
            if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
                return True
        return self._bracket_hit(long=is_long, high=high, low=low)

    def _set_brackets(self, *, long: bool, entry: float) -> None:
        stop = float(self.config.stop_loss_offset)
        take = float(self.config.take_profit_offset)
        if long:
            self._stop_price = entry - stop
            self._take_profit_price = entry + take
        else:
            self._stop_price = entry + stop
            self._take_profit_price = entry - take

    def _open(self, side: OrderSide, close: float) -> None:
        if self._enter(side, close):
            self._set_brackets(long=side == OrderSide.BUY, entry=close)

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_brackets()
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool] | None:
        o = bar.open.as_double()
        h = bar.high.as_double()
        l = bar.low.as_double()
        c = bar.close.as_double()
        self._ohlc.appendleft((o, h, l, c))

        if self._prev_close is not None:
            change = c - self._prev_close
            self._up.update(max(change, 0.0))
            self._down.update(max(-change, 0.0))
        self._prev_close = c

        enter_long = enter_short = exit_long = exit_short = False
        if not self._up._ready or not self._down._ready:
            return None if trade else None

        down_val = self._down.value
        rsi = 100.0 if down_val == 0.0 else (
            0.0 if self._up.value == 0.0 else 100.0 - 100.0 / (1.0 + self._up.value / down_val)
        )
        prev_rsi = self._prev_rsi
        self._prev_rsi = rsi

        if trade and prev_rsi is not None:
            low_line = float(self.config.rsi_lower_line)
            up_line = float(self.config.rsi_upper_line)
            enter_long = prev_rsi < low_line and rsi > low_line
            enter_short = prev_rsi > up_line and rsi < up_line
            p_hammer, p_i_hammer = self._hammer_flags()
            exit_long = p_i_hammer
            exit_short = p_hammer

        return enter_long, enter_short, exit_long, exit_short

    def _hammer_flags(self) -> tuple[bool, bool]:
        if len(self._ohlc) < 3:
            return False, False
        o, h, l, c = self._ohlc[0]
        span = h - l
        if span <= 0.0:
            return False, False
        body = abs(o - c)
        if (body / max(h, l)) * 10000.0 <= float(self.config.min_body_factor):
            return False, False

        pct_cp = float(self.config.directional_pbar_pct) * 0.01
        pct_rp = float(self.config.reversal_pbar_pct) * 0.01
        pblb = int(self.config.reversal_pin_lookback)

        lows = [x[2] for x in list(self._ohlc)[:pblb]]
        highs = [x[1] for x in list(self._ohlc)[:pblb]]
        p_bar_dn = o < h - span * pct_cp and c < h - span * pct_cp
        p_bar_up = o > l + span * pct_cp and c > l + span * pct_cp
        p_bar_r_up = (
            o > h - span * (1.0 - pct_rp)
            and c > h - span * (1.0 - pct_rp)
            and l <= min(lows)
        )
        p_bar_r_dn = (
            o < h - span * pct_rp
            and c < h - span * pct_rp
            and h >= max(highs)
        )
        p_hammer = p_bar_up and not p_bar_r_up and not p_bar_r_dn
        p_i_hammer = p_bar_dn and not p_bar_r_up and not p_bar_r_dn
        return p_hammer, p_i_hammer

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._up = _WilderRma(int(self.config.rsi_length))
        self._down = _WilderRma(int(self.config.rsi_length))
        self._prev_close = None
        self._prev_rsi = None
        self._ohlc.clear()
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
