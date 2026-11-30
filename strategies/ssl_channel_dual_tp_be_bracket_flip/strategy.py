from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _ssl_levels(
    *,
    close: float,
    sma_high: float,
    sma_low: float,
    prev_hlv: int,
) -> tuple[int, float, float]:
    if close > sma_high:
        hlv = 1
    elif close < sma_low:
        hlv = -1
    else:
        hlv = prev_hlv
    if hlv < 0:
        return hlv, sma_high, sma_low
    return hlv, sma_low, sma_high


@dataclass
class _BracketState:
    side: str
    entry_price: float
    tp1_price: float
    tp2_price: float
    sl_price: float
    tp1_reached: bool = False


STRATEGY_SLUG = "ssl-channel-dual-tp-be-bracket-flip"


class SslChannelDualTpBeBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ssl_length: PositiveInt = 10
    channel_multiplier: PositiveFloat = 1.0
    tp1_pct: PositiveFloat = 1.0
    tp2_pct: PositiveFloat = 20.0
    stop_loss_pct: PositiveFloat = 3.0
    first_tranche_fraction: PositiveFloat = 0.5
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SslChannelDualTpBeBracketFlip(Strategy):
    """SSL channel close breakout with dual take-profit and break-even stop.

    FMZ index 5700 (Efficient-Oscillation-Breakthrough-Dual-Stop-Profit-and-Stop-Loss-Strategy.md).
    ``sma(high*mult)`` / ``sma(low/mult)`` SSL bands; long on ``crossover(close, sslUp)``,
    short on ``crossunder(close, sslDown)``. TP1 closes half at 1%, moves stop to break-even;
    TP2 at 20%; initial stop 3%. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Review fix 2026-08-21: keep checking TP2 after TP1 partial (Pine ``close >= tp2Price``).

    Strategy Refactor V3: the opening order (only when flat) goes through the shared
    managed capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). The TP1 partial close stays reduce-only from
    the filled entry quantity. The source stop (from the entry signal close), break-even
    and TP2 exits are kept; after a restart an open position gets its bracket rebuilt from
    the actual average entry and current quantity, and a net position without a strategy
    position record is closed. Full exits latch (cancel orders, reduce-only close) until
    flat with nothing pending; no entry on that path.
    """

    def __init__(self, config: SslChannelDualTpBeBracketFlipConfig) -> None:
        super().__init__(config)
        if config.first_tranche_fraction >= 1.0:
            raise ValueError("first_tranche_fraction must be less than 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sma_high = SimpleMovingAverage(int(config.ssl_length))
        self._sma_low = SimpleMovingAverage(int(config.ssl_length))
        self._hlv = 0
        self._prev_close = 0.0
        self._prev_ssl_up = 0.0
        self._prev_ssl_down = 0.0
        self._state: _BracketState | None = None
        self._entry_qty = None
        self._exit_pending = False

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
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        orphan = in_position and self._state is None and not self._restore_state(is_long)
        if self._exit_pending or orphan:
            # A net position without a strategy position record is closed, never held unprotected.
            self._clear_state()
            if self._latch_exit(in_position):
                return
            in_position = False
        if signals is None or self._has_pending():
            return
        if self._state is not None and not in_position:
            self._clear_state()  # entry never filled

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()

        if self._state is not None:
            action = self._manage_bracket(close=close, high=high, low=low)
            if action == "exit_all":
                self._clear_state()
                self._latch_exit(True)
                return
            if action == "take_first":
                if not self._take_first_tranche():
                    self._state.tp1_reached = False
                return

        is_flat = not self.portfolio.is_net_long(trade_id) and not self.portfolio.is_net_short(trade_id)
        if is_flat and signals["long_entry"]:
            self._open("LONG", close)
        elif is_flat and signals["short_entry"]:
            self._open("SHORT", close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        mult = float(self.config.channel_multiplier)
        self._sma_high.update_raw(high * mult)
        self._sma_low.update_raw(low / mult if mult > 0.0 else low)
        if not self._sma_high.initialized or not self._sma_low.initialized:
            self._prev_close = close
            return None

        self._hlv, ssl_down, ssl_up = _ssl_levels(
            close=close,
            sma_high=float(self._sma_high.value),
            sma_low=float(self._sma_low.value),
            prev_hlv=self._hlv or 0,
        )

        long_entry = short_entry = False
        if trade and self._prev_ssl_up > 0.0:
            long_entry = _crossed_over(self._prev_close, self._prev_ssl_up, close, ssl_up)
            short_entry = _crossed_under(self._prev_close, self._prev_ssl_down, close, ssl_down)

        self._prev_close = close
        self._prev_ssl_up = ssl_up
        self._prev_ssl_down = ssl_down
        if not trade:
            return None
        return {"long_entry": long_entry, "short_entry": short_entry}

    def _restore_state(self, is_long: bool) -> bool:
        """Rebuild the bracket from the actual average entry and quantity after a restart."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        tp1 = float(self.config.tp1_pct) / 100.0
        tp2 = float(self.config.tp2_pct) / 100.0
        sl = float(self.config.stop_loss_pct) / 100.0
        sign = 1.0 if is_long else -1.0
        self._state = _BracketState(
            side="LONG" if is_long else "SHORT",
            entry_price=entry,
            tp1_price=entry * (1.0 + sign * tp1),
            tp2_price=entry * (1.0 + sign * tp2),
            sl_price=entry * (1.0 - sign * sl),
        )
        self._entry_qty = positions[0].quantity
        return True

    def _open(self, side: str, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        tp1 = float(self.config.tp1_pct) / 100.0
        tp2 = float(self.config.tp2_pct) / 100.0
        sl = float(self.config.stop_loss_pct) / 100.0
        if side == "LONG":
            self._state = _BracketState(
                side=side,
                entry_price=price,
                tp1_price=price * (1.0 + tp1),
                tp2_price=price * (1.0 + tp2),
                sl_price=price * (1.0 - sl),
            )
            order_side = OrderSide.BUY
        else:
            self._state = _BracketState(
                side=side,
                entry_price=price,
                tp1_price=price * (1.0 - tp1),
                tp2_price=price * (1.0 - tp2),
                sl_price=price * (1.0 + sl),
            )
            order_side = OrderSide.SELL
        self._entry_qty = qty
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=order_side,
                quantity=qty,
            ),
        )

    def _manage_bracket(self, *, close: float, high: float, low: float) -> str | None:
        assert self._state is not None
        st = self._state
        if st.side == "LONG":
            if close >= st.tp2_price:
                return "exit_all"
            if not st.tp1_reached and close >= st.tp1_price:
                st.tp1_reached = True
                return "take_first"
            if st.tp1_reached and close < st.tp1_price:
                return "exit_all"
            if st.tp1_reached and low <= st.entry_price:
                return "exit_all"
            if not st.tp1_reached and low <= st.sl_price:
                return "exit_all"
            return None

        if close <= st.tp2_price:
            return "exit_all"
        if not st.tp1_reached and close <= st.tp1_price:
            st.tp1_reached = True
            return "take_first"
        if st.tp1_reached and close > st.tp1_price:
            return "exit_all"
        if st.tp1_reached and high >= st.entry_price:
            return "exit_all"
        if not st.tp1_reached and high >= st.sl_price:
            return "exit_all"
        return None

    def _take_first_tranche(self) -> bool:
        assert self.instrument is not None and self._state is not None and self._entry_qty is not None
        raw = self._entry_qty.as_double() * float(self.config.first_tranche_fraction)
        try:
            qty = self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return False
        side = OrderSide.SELL if self._state.side == "LONG" else OrderSide.BUY
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
                reduce_only=True,
            ),
        )
        return True

    def _clear_state(self) -> None:
        self._state = None
        self._entry_qty = None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._sma_high.reset()
        self._sma_low.reset()
        self._hlv = 0
        self._prev_close = self._prev_ssl_up = self._prev_ssl_down = 0.0
        self._clear_state()
        self._exit_pending = False
