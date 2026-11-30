from __future__ import annotations

from collections import deque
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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ehlers-smoothed-rsi-band-flip"

class _EhlersSmoothedRsi:
    """John Ehlers smoothed RSI core from Pine ``xValue`` momentum sums."""

    def __init__(self, length: int) -> None:
        self._length = length
        self._closes: deque[float] = deque(maxlen=4)
        self._prev_x: float | None = None
        self._up_moves: deque[float] = deque(maxlen=length)
        self._down_moves: deque[float] = deque(maxlen=length)
        self.value = 0.0

    @property
    def initialized(self) -> bool:
        return len(self._closes) >= 4 and len(self._up_moves) >= self._length

    def update(self, close: float) -> float | None:
        self._closes.append(close)
        if len(self._closes) < 4:
            return None
        closes = list(self._closes)
        x_value = (closes[-1] + 2.0 * closes[-2] + 2.0 * closes[-3] + closes[-4]) / 6.0
        up_move = 0.0
        down_move = 0.0
        if self._prev_x is not None:
            if x_value > self._prev_x:
                up_move = x_value - self._prev_x
            elif x_value < self._prev_x:
                down_move = self._prev_x - x_value
        self._prev_x = x_value
        self._up_moves.append(up_move)
        self._down_moves.append(down_move)
        if len(self._up_moves) < self._length:
            return None
        cu = sum(self._up_moves)
        cd = sum(self._down_moves)
        total = cu + cd
        self.value = cu / total if total != 0.0 else 0.0
        return self.value

    def reset(self) -> None:
        self._closes.clear()
        self._prev_x = None
        self._up_moves.clear()
        self._down_moves.clear()
        self.value = 0.0


class EhlersSmoothedRsiBandFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 10
    top_band: PositiveFloat = 0.8
    low_band: PositiveFloat = 0.2
    reverse: bool = False
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EhlersSmoothedRsiBandFlip(Strategy):
    """Ehlers smoothed RSI sticky flip with 0.8/0.2 band thresholds.

    FMZ index 4530 (平滑RSI回测策略V2Smoothed-RSI-Backtesting-Strategy-V2.md).
    Pine ``nRes=CU/(CU+CD)`` on Ehlers ``xValue``; sticky ``pos`` is 1 when
    ``nRes>TopBand``, -1 when ``nRes<LowBand``, else unchanged. ``strategy.entry``
    long/short on ``possig`` (optional reverse). Differs from index 3650
    ``ehlers_smoothed_rsi_flip`` (0/1 boundary). Source ``period: 30m`` →
    ``30-MINUTE-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. A stance flip closes the open position reduce-only first
    and defers the new entry until on_position_closed proves the account flat with no
    pending orders. The added stop_loss_pct loss exit (not in the source) closes
    reduce-only when a completed bar breaches the percentage from the actual average
    entry price, then latches until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: EhlersSmoothedRsiBandFlipConfig) -> None:
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        super().__init__(config)
        if float(config.low_band) >= float(config.top_band):
            raise ValueError("low_band must be < top_band")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._core = _EhlersSmoothedRsi(int(config.length))
        self._pos = 0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        target = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if not target or self._has_pending():
            return
        close = bar.close.as_double()
        side = OrderSide.BUY if target > 0 else OrderSide.SELL
        aligned = is_long if target > 0 else is_short
        opposite = is_short if target > 0 else is_long
        if aligned:
            return
        if opposite:
            # Reverse by closing first; the entry opens only once flat with nothing pending.
            self._deferred_entry = (side, close)
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _advance(self, bar: Bar, *, trade: bool) -> int | None:
        n_res = self._core.update(bar.close.as_double())
        if n_res is None:
            return None
        if n_res > float(self.config.top_band):
            pos = 1
        elif n_res < float(self.config.low_band):
            pos = -1
        else:
            pos = self._pos
        self._pos = pos
        signal = -pos if self.config.reverse else pos
        if not trade:
            return None
        return signal

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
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
        self._core.reset()
        self._pos = 0
        self._exit_pending = False
        self._deferred_entry = None
