from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


STRATEGY_SLUG = "rolling-vwap-rsi-cross-flip"


class RollingVwapRsiCrossFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    vwap_period: PositiveInt = 960
    rsi_period: PositiveInt = 960
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RollingVwapRsiCrossFlip(Strategy):
    """Rolling typical-price VWAP cross with RSI confirmation and signal exits.

    FMZ index 4601 (VWAP-and-RSI-Crossover-Strategy.md). Long when close crosses
    above rolling VWAP and RSI > 30; short when close crosses below VWAP and
    RSI < 70. Exit long on close cross under VWAP or RSI > 70; exit short on
    close cross over VWAP or RSI < 30. Pine ``strategy.exit(..., when=)`` is a
    market close. Rolling VWAP is ``sum(hlc3*volume, period) / sum(volume, period)``
    (bar-volume approximation; not a session VWAP). Source ``period: 2d`` is not
    a Binance kline; mapped to ``1-HOUR-LAST-EXTERNAL`` with length rescale
    20 * 48 = 960 so the lookback stays ~40 calendar days.
    Managed ``order_fraction`` sizing replaces Pine ``qty=1``.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and exposure gate; a reversal
    closes reduce-only first and opens only once flat; added percent stop from the actual
    average entry with an exit latch.
    """

    def __init__(self, config: RollingVwapRsiCrossFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_equivalent_leverage is None or config.max_equivalent_leverage <= 0.0:
            raise ValueError("max_equivalent_leverage must be positive")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_bar_type = config.bar_type
        period = int(config.vwap_period)
        self._rsi = RelativeStrengthIndex(int(config.rsi_period), ma_type=MovingAverageType.WILDER)
        self._pv: deque[float] = deque(maxlen=period)
        self._vol: deque[float] = deque(maxlen=period)
        self._prev_close: float | None = None
        self._prev_vwap: float | None = None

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
        long_sig, short_sig, exit_long, exit_short = self._advance(bar, trade=True)
        if self._risk_exit(bar):
            return
        iid = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)

        if not self._has_pending():
            if long_sig:
                if is_short:
                    self._flip(OrderSide.BUY, close)
                    return
                if not is_long:
                    self._enter(OrderSide.BUY, close)
                    is_long = True
            if short_sig:
                if is_long:
                    self._flip(OrderSide.SELL, close)
                    return
                if not is_short:
                    self._enter(OrderSide.SELL, close)
                    is_short = True

        if exit_long and is_long:
            self.close_all_positions(iid, reduce_only=True)
        elif exit_short and is_short:
            self.close_all_positions(iid, reduce_only=True)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool]:
        del trade
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        typical = (high + low + close) / 3.0
        prev_close = self._prev_close
        prev_vwap = self._prev_vwap
        self._pv.append(typical * volume)
        self._vol.append(volume)
        self._rsi.update_raw(close)
        self._prev_close = close
        period = int(self.config.vwap_period)
        if not self._rsi.initialized or len(self._vol) < period:
            self._prev_vwap = None
            return False, False, False, False
        total_vol = sum(self._vol)
        if total_vol <= 0.0:
            self._prev_vwap = None
            return False, False, False, False
        vwap = sum(self._pv) / total_vol
        self._prev_vwap = vwap
        rsi_val = float(self._rsi.value) * 100.0
        if prev_close is None or prev_vwap is None:
            return False, False, False, False
        os_level = float(self.config.rsi_oversold)
        ob_level = float(self.config.rsi_overbought)
        long_sig = _crossed_over(prev_close, prev_vwap, close, vwap) and rsi_val > os_level
        short_sig = _crossed_under(prev_close, prev_vwap, close, vwap) and rsi_val < ob_level
        exit_long = _crossed_under(prev_close, prev_vwap, close, vwap) or rsi_val > ob_level
        exit_short = _crossed_over(prev_close, prev_vwap, close, vwap) or rsi_val < os_level
        return long_sig, short_sig, exit_long, exit_short

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _risk_exit(self, bar: Bar) -> bool:
        """Run the percent stop and exit latch; True while the exit is still in progress."""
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, checked on a completed bar."""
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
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
        self._rsi.reset()
        self._pv.clear()
        self._vol.clear()
        self._prev_close = None
        self._prev_vwap = None
