from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self._period = period
        self._prev: float | None = None
        self._avg_gain = 0.0
        self._avg_loss = 0.0
        self._count = 0
        self.value = 50.0

    @property
    def initialized(self) -> bool:
        return self._count >= self._period

    def update(self, close: float) -> None:
        if self._prev is None:
            self._prev = close
            return
        change = close - self._prev
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self._count += 1
        if self._count <= self._period:
            self._avg_gain += gain
            self._avg_loss += loss
            if self._count == self._period:
                self._avg_gain /= self._period
                self._avg_loss /= self._period
                self._set_value()
        else:
            self._avg_gain = (self._avg_gain * (self._period - 1) + gain) / self._period
            self._avg_loss = (self._avg_loss * (self._period - 1) + loss) / self._period
            self._set_value()
        self._prev = close

    def _set_value(self) -> None:
        if self._avg_loss == 0.0:
            self.value = 100.0
        else:
            rs = self._avg_gain / self._avg_loss
            self.value = 100.0 - (100.0 / (1.0 + rs))

    def reset(self) -> None:
        self._prev = None
        self._avg_gain = 0.0
        self._avg_loss = 0.0
        self._count = 0
        self.value = 50.0


class _Cci:
    def __init__(self, length: int) -> None:
        self._length = length
        self._closes: deque[float] = deque(maxlen=length)
        self.value = 0.0

    @property
    def initialized(self) -> bool:
        return len(self._closes) >= self._length

    def update(self, close: float) -> None:
        self._closes.append(close)
        if not self.initialized:
            return
        seq = list(self._closes)
        mean = sum(seq) / len(seq)
        mad = sum(abs(x - mean) for x in seq) / len(seq)
        self.value = 0.0 if mad == 0.0 else (close - mean) / (0.015 * mad)

    def reset(self) -> None:
        self._closes.clear()
        self.value = 0.0


STRATEGY_SLUG = "rsi-cci-overstay-close"


class RsiCciOverstayCloseConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 30
    rsi_over_length: PositiveInt = 14
    cci_length: PositiveInt = 20
    cci_buy_threshold: float = -100.0
    cci_sell_threshold: float = 100.0
    stay_time_frames: PositiveInt = 2
    stay_time_frames_over: PositiveInt = 2
    rsi_long_filter: float = 53.0
    rsi_short_filter: float = 47.0
    over_buy_rsi: float = 31.0
    over_sell_rsi: float = 69.0
    over_buy_cci: float = -120.0
    over_sell_cci: float = 120.0
    rsi_exit_gain: float = 12.0
    rsi_exit_loss: float = 8.0
    cci_exit_delta: float = 100.0
    ema_trend_length: PositiveInt = 200
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RsiCciOverstayClose(Strategy):
    """RSI/CCI overstay entries with dynamic RSI/CCI delta exits.

    FMZ index 5225 (自适应双重指标交叉智能择时交易策略-Adaptive-Dual-Indicator-Cross-Smart-Timing-Trading-Strategy.md).
    Executable Pine opens on ``buyOverCondition`` / ``sellOverCondition`` only; the CCI
    stay plot signals are not wired to ``strategy.entry``. Exits close on RSI delta or
    CCI delta from stored entry readings. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    EMA200 is plot-only in Pine and omitted from entries/exits.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite overstay signal (or a same-bar re-entry after a
    delta exit) closes reduce-only first and defers the entry until ``on_position_closed``
    proves the account flat with no pending orders. Entry RSI/CCI readings are recorded
    when the opening order is submitted. The added ``stop_loss_pct`` loss exit (not in the
    source) closes reduce-only when a signal bar breaches the percentage from the actual
    average entry price, then latches (cancel open orders, keep closing) until flat with
    nothing pending; a net position without a strategy position record is closed the same way.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: RsiCciOverstayCloseConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._rsi_over = _WilderRsi(int(config.rsi_over_length))
        self._cci = _Cci(int(config.cci_length))
        self._ema200 = ExponentialMovingAverage(int(config.ema_trend_length))
        self._bar_index = 0
        self._buy_over_entry_bar: int | None = None
        self._sell_over_entry_bar: int | None = None
        self._is_long_open = False
        self._is_short_open = False
        self._entry_rsi_long: float | None = None
        self._entry_rsi_short: float | None = None
        self._entry_cci_long: float | None = None
        self._entry_cci_short: float | None = None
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
        state = self._advance(bar, trade=True)
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if state is None:
            return
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if not in_position and not self._has_pending():
            # No live position: entry readings of a closed/failed entry no longer apply.
            self._clear_long_state()
            self._clear_short_state()
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        closed_now = False
        if self._is_long_open and is_long:
            exit_rsi = (
                self._entry_rsi_long is not None
                and state["rsi"] >= (self._entry_rsi_long + self.config.rsi_exit_gain)
            ) or (
                self._entry_rsi_long is not None
                and state["rsi"] <= (self._entry_rsi_long - self.config.rsi_exit_loss)
            )
            exit_cci = (
                self._entry_cci_long is not None
                and state["cci"] <= (self._entry_cci_long - self.config.cci_exit_delta)
            )
            if exit_rsi or exit_cci:
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_long_state()
                is_long = False
                closed_now = True

        if self._is_short_open and is_short:
            exit_rsi = (
                self._entry_rsi_short is not None
                and state["rsi"] <= (self._entry_rsi_short - self.config.rsi_exit_gain)
            ) or (
                self._entry_rsi_short is not None
                and state["rsi"] >= (self._entry_rsi_short + self.config.rsi_exit_loss)
            )
            exit_cci = (
                self._entry_cci_short is not None
                and state["cci"] >= (self._entry_cci_short + self.config.cci_exit_delta)
            )
            if exit_rsi or exit_cci:
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_short_state()
                is_short = False
                closed_now = True

        if closed_now and self._is_flat() and not self._has_pending():
            # The delta exit already filled; the account is flat with nothing pending.
            closed_now = False
        if not closed_now and self._has_pending():
            return

        side: OrderSide | None = None
        if state["buy_over"] and not is_long:
            side = OrderSide.BUY
        elif state["sell_over"] and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        entry = (side, bar.close.as_double(), state["rsi"], state["cci"])
        if closed_now or is_long or is_short:
            # Close the live position first; open only once actually flat.
            self._deferred_entry = entry
            if is_long or is_short:
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_long_state()
                self._clear_short_state()
            return
        self._enter(*entry)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._clear_long_state()
        self._clear_short_state()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool):
        close = bar.close.as_double()
        self._rsi.update(close)
        self._rsi_over.update(close)
        self._cci.update(close)
        self._ema200.update_raw(close)
        if not self._rsi.initialized or not self._rsi_over.initialized or not self._cci.initialized:
            return None

        rsi = self._rsi.value
        rsi_over = self._rsi_over.value
        cci = self._cci.value

        if rsi_over <= self.config.over_buy_rsi and cci <= self.config.over_buy_cci:
            if self._buy_over_entry_bar is None:
                self._buy_over_entry_bar = self._bar_index
        else:
            self._buy_over_entry_bar = None

        if rsi_over >= self.config.over_sell_rsi and cci >= self.config.over_sell_cci:
            if self._sell_over_entry_bar is None:
                self._sell_over_entry_bar = self._bar_index
        else:
            self._sell_over_entry_bar = None

        buy_over = (
            self._buy_over_entry_bar is not None
            and (self._bar_index - self._buy_over_entry_bar) >= int(self.config.stay_time_frames_over)
        )
        sell_over = (
            self._sell_over_entry_bar is not None
            and (self._bar_index - self._sell_over_entry_bar) <= int(self.config.stay_time_frames_over)
        )

        self._bar_index += 1
        if not trade:
            return None
        return {
            "rsi": rsi,
            "cci": cci,
            "buy_over": buy_over,
            "sell_over": sell_over,
        }

    def _clear_long_state(self) -> None:
        self._is_long_open = False
        self._entry_rsi_long = None
        self._entry_cci_long = None

    def _clear_short_state(self) -> None:
        self._is_short_open = False
        self._entry_rsi_short = None
        self._entry_cci_short = None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, rsi: float, cci: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )
        if side == OrderSide.BUY:
            self._clear_short_state()
            self._is_long_open = True
            self._entry_rsi_long = rsi
            self._entry_cci_long = cci
        else:
            self._clear_long_state()
            self._is_short_open = True
            self._entry_rsi_short = rsi
            self._entry_cci_short = cci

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
        self._rsi.reset()
        self._rsi_over.reset()
        self._cci.reset()
        self._ema200.reset()
        self._bar_index = 0
        self._buy_over_entry_bar = None
        self._sell_over_entry_bar = None
        self._clear_long_state()
        self._clear_short_state()
        self._exit_pending = False
        self._deferred_entry = None
