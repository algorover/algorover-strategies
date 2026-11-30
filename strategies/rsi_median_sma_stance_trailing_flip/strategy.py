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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _rma(previous: float | None, value: float, length: int) -> float:
    if previous is None:
        return value
    return (previous * (length - 1) + value) / length


def _median_rsi_values(
    *,
    rsi_length: int,
    ma_length: int,
    closes: list[float],
    use_open: bool,
) -> tuple[list[float], list[float]]:
    """Return median-shifted RSI series and its SMA like the Pine source."""
    rsi_values: list[float] = []
    rsi_ma_values: list[float] = []
    rsi_up: float | None = None
    rsi_down: float | None = None
    ma_window: deque[float] = deque(maxlen=ma_length)
    for index in range(len(closes)):
        source_index = index if use_open else max(index - 1, 0)
        if index == 0 and not use_open:
            rsi_values.append(0.0)
            continue
        delta = closes[source_index] - closes[max(source_index - 1, 0)]
        rsi_up = _rma(rsi_up, max(delta, 0.0), rsi_length)
        rsi_down = _rma(rsi_down, max(-delta, 0.0), rsi_length)
        if rsi_down == 0.0:
            rsi = 100.0
        elif rsi_up == 0.0:
            rsi = 0.0
        else:
            rsi = 100.0 - (100.0 / (1.0 + rsi_up / rsi_down))
        shifted = rsi - 50.0
        rsi_values.append(shifted)
        ma_window.append(shifted)
        rsi_ma_values.append(sum(ma_window) / len(ma_window))
    return rsi_values, rsi_ma_values


def stance_trade_direction(rsi_ma: float, *, invert: bool) -> bool:
    if invert:
        return rsi_ma >= 0.0
    return rsi_ma <= 0.0


STRATEGY_SLUG = "rsi-median-sma-stance-trailing-flip"


class RsiMedianSmaStanceTrailingFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 1
    ma_length: PositiveInt = 6
    rsi_source: str = "open"
    invert_trade: bool = False
    use_trailing_stop: bool = True
    trail_pct: PositiveFloat = 0.12
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RsiMedianSmaStanceTrailingFlip(Strategy):
    """Median-shifted RSI versus its SMA stance flip with trailing stop.

    FMZ index 5005 (移动平均与相对强弱指标策略). Pine ``tradeDirection`` is true
    when ``rsiMa <= 0`` (non-inverted); long on rising edge, short on falling edge,
    with optional ``trail_points`` exit. Source ``period: 10m`` unsupported on
    Binance → ``1-HOUR-LAST-EXTERNAL``; lengths rescaled 8→1 and 34→6; 120 points
    → ``trail_pct`` 0.12 for BTC-scale perps.

    Review 2026-08-20: open-source RSI used ``delta = open - open`` (always zero);
    fixed to Pine ``change(open)`` via previous bar open.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and exposure gate; a reversal
    closes reduce-only first and opens only once flat; the trailing stop is re-anchored at the
    actual average entry after a restart; an added ``stop_loss_pct`` stop from the actual average
    entry is always on; stop exits latch reduce-only until flat with nothing pending.
    """

    def __init__(self, config: RsiMedianSmaStanceTrailingFlipConfig) -> None:
        super().__init__(config)
        if config.rsi_source not in {"open", "close"}:
            raise ValueError("rsi_source must be open or close")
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
        if not 0.01 <= config.trail_pct < 100.0:
            raise ValueError("trail_pct must be at least 0.01 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_bar_type = config.bar_type
        self._use_open = config.rsi_source == "open"
        self._rsi_up: float | None = None
        self._rsi_down: float | None = None
        self._prev_source: float | None = None
        self._prev_prev_source: float | None = None
        self._rsi_window: deque[float] = deque(maxlen=int(config.ma_length))
        self._prev_direction: bool | None = None
        self._trail_extreme: float | None = None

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
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        exit_hit = False
        if in_position and not self._exit_pending:
            if self._trail_extreme is None and not self._rebuild_trail():
                # Net position without a strategy position record: exit rather than hold unprotected.
                exit_hit = True
            else:
                exit_hit = self._risk_exit_hit(
                    bar.high.as_double(), bar.low.as_double(), is_long=is_long,
                ) or self._trail_hit(close, is_long=is_long)
        if self._exit_pending or exit_hit:
            self._trail_extreme = None
            if self._latch_exit(in_position):
                self._advance(bar, trade=False)
                return
            is_long = is_short = False
        if self._has_pending():
            self._advance(bar, trade=False)
            return

        go_long, kill_long, go_short, kill_short = self._advance(bar, trade=True)
        if kill_long and is_long:
            if go_short:
                self._flip(OrderSide.SELL, close)
                return
            self.close_all_positions(trade_id, reduce_only=True)
            self._trail_extreme = None
            return
        if kill_short and is_short:
            if go_long:
                self._flip(OrderSide.BUY, close)
                return
            self.close_all_positions(trade_id, reduce_only=True)
            self._trail_extreme = None
            return

        if go_long and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
                return
            self._enter(OrderSide.BUY, close)
            self._trail_extreme = close
        elif go_short and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
                return
            self._enter(OrderSide.SELL, close)
            self._trail_extreme = close

    def _rebuild_trail(self) -> bool:
        """Restart path: anchor the trailing extreme at the actual average entry price."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        self._trail_extreme = entry
        return True

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, bool, bool]:
        open_px = bar.open.as_double()
        close = bar.close.as_double()
        prev_direction = self._prev_direction

        go_long = kill_long = go_short = kill_short = False
        delta: float | None = None
        if self._use_open:
            if self._prev_source is not None:
                delta = open_px - self._prev_source
        elif self._prev_source is not None:
            prev_prev = self._prev_prev_source if self._prev_prev_source is not None else self._prev_source
            delta = self._prev_source - prev_prev

        if delta is not None:
            self._rsi_up = _rma(self._rsi_up, max(delta, 0.0), int(self.config.rsi_length))
            self._rsi_down = _rma(
                self._rsi_down,
                max(-delta, 0.0),
                int(self.config.rsi_length),
            )
            if self._rsi_up is not None and self._rsi_down is not None:
                if self._rsi_down == 0.0:
                    rsi = 100.0
                elif self._rsi_up == 0.0:
                    rsi = 0.0
                else:
                    rsi = 100.0 - (100.0 / (1.0 + self._rsi_up / self._rsi_down))
                shifted = rsi - 50.0
                self._rsi_window.append(shifted)
                if len(self._rsi_window) == self._rsi_window.maxlen and trade:
                    rsi_ma = sum(self._rsi_window) / len(self._rsi_window)
                    direction = stance_trade_direction(
                        rsi_ma,
                        invert=self.config.invert_trade,
                    )
                    if prev_direction is not None:
                        go_long = not prev_direction and direction
                        kill_long = prev_direction and not direction
                        go_short = prev_direction and not direction
                        kill_short = not prev_direction and direction
                    self._prev_direction = direction

        if self._use_open:
            self._prev_source = open_px
        else:
            self._prev_prev_source = self._prev_source
            self._prev_source = close
        return go_long, kill_long, go_short, kill_short

    def _trail_hit(self, close: float, *, is_long: bool) -> bool:
        if not self.config.use_trailing_stop:
            return False
        trail = float(self.config.trail_pct) / 100.0
        if is_long:
            self._trail_extreme = max(self._trail_extreme or close, close)
            return close <= (self._trail_extreme or close) * (1.0 - trail)
        self._trail_extreme = min(self._trail_extreme or close, close)
        return close >= (self._trail_extreme or close) * (1.0 + trail)

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self._trail_extreme = None
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)
        self._trail_extreme = price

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
        self._exit_pending = False
        self._deferred_entry = None
        self._rsi_up = None
        self._rsi_down = None
        self._prev_source = None
        self._prev_prev_source = None
        self._rsi_window.clear()
        self._prev_direction = None
        self._trail_extreme = None
