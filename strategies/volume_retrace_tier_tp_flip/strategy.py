from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, RelativeStrengthIndex, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

STRATEGY_SLUG = "volume-retrace-tier-tp-flip"


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class VolumeRetraceTierTpFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    rsi_period: PositiveInt = 14
    vol_length: PositiveInt = 20
    vol_multiplier: PositiveFloat = 2.0
    trail_offset_pct: PositiveFloat = 1.0
    retrace_factor: PositiveFloat = 0.8
    take_profit_1_pct: PositiveFloat = 1.0
    take_profit_2_pct: PositiveFloat = 2.0
    take_profit_3_pct: PositiveFloat = 3.0
    trail_for_tp: bool = True
    warmup_days: PositiveInt = 40
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class VolumeRetraceTierTpFlip(Strategy):
    """MA cross + volume spike retrace entry with tiered take-profits.

    FMZ index 3661 (基于量价回落与多重止盈的先进交易策略Advanced-Strategy-with-Volume-and-Price-Pullback-Multiple-Take-Profit.md).
    Executable Pine: arm on MA cross + RSI filter + volume spike; enter after volume/price
    retrace. Three partial TPs at 1/2/3% (33/33/34%) with optional ATR trail offsets; opposite MA cross
    closes position. ``notional_fraction`` replaces fixed USDT sizing. Source TF 1h.

    Review 2026-08-17: fixed opposite-cross exit wiring and tiered partial closes.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    Added loss exit (not in the source): a completed-bar breach of ``stop_loss_pct`` from
    the actual average fill (``avg_px_open``) cancels open orders and closes reduce-only
    through a persistent latch until flat with nothing pending; a position without a
    strategy record is closed the same way.
    The source trailing stop only arms after a take-profit tier, so it is not a loss exit.
    When an exit and a retrace entry fall on the same bar, the entry waits for
    ``on_position_closed`` to prove the account flat with nothing pending.
    """

    def __init__(self, config: VolumeRetraceTierTpFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._fast_ma = SimpleMovingAverage(int(config.fast_length))
        self._slow_ma = SimpleMovingAverage(int(config.slow_length))
        self._vol_ma = SimpleMovingAverage(int(config.vol_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_period), ma_type=MovingAverageType.WILDER)
        self._atr = AverageTrueRange(14)
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._spike_volume: float | None = None
        self._spike_price: float | None = None
        self._direction: int = 0
        self._tp_hit: set[int] = set()
        self._trail_stop = 0.0
        self._entry_qty = 0.0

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
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        long_cond, short_cond = self._advance(bar, trade=True)
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_exit = in_position and self._loss_hit(high, low, is_long=is_long)
        if self._exit_pending or risk_exit:
            self._clear_trade()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return
        closed = False
        if is_long or is_short:
            entry = self._fill_price() or close
            if is_long:
                if short_cond:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    is_long = False
                    closed = True
                    self._clear_trade()
                else:
                    self._manage_long_tps(entry, high, low)
                    if self._trail_stop > 0.0 and low <= self._trail_stop:
                        self.close_all_positions(self.config.instrument_id, reduce_only=True)
                        is_long = False
                        closed = True
                        self._clear_trade()
            elif is_short:
                if long_cond:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    is_short = False
                    closed = True
                    self._clear_trade()
                else:
                    self._manage_short_tps(entry, high, low)
                    if self._trail_stop > 0.0 and high >= self._trail_stop:
                        self.close_all_positions(self.config.instrument_id, reduce_only=True)
                        is_short = False
                        closed = True
                        self._clear_trade()

        if not is_long and not is_short:
            volume = bar.volume.as_double()
            trail = float(self.config.trail_offset_pct) / 100.0
            retrace = float(self.config.retrace_factor)
            side: OrderSide | None = None
            if (
                self._direction == 1
                and self._spike_volume is not None
                and self._spike_price is not None
                and volume < self._spike_volume * retrace
                and close < self._spike_price * (1.0 - trail)
            ):
                side = OrderSide.BUY
            elif (
                self._direction == -1
                and self._spike_volume is not None
                and self._spike_price is not None
                and volume < self._spike_volume * retrace
                and close > self._spike_price * (1.0 + trail)
            ):
                side = OrderSide.SELL
            if side is not None:
                if closed:
                    # The old side is still open until the close fills; open only once flat.
                    self._deferred_entry = (side, close)
                else:
                    self._enter(side, close)
                self._spike_volume = None
                self._direction = 0
                self._tp_hit.clear()
                self._trail_stop = 0.0

    def _clear_trade(self) -> None:
        self._entry_qty = 0.0
        self._trail_stop = 0.0
        self._tp_hit.clear()

    def _manage_long_tps(self, entry: float, high: float, low: float) -> None:
        tiers = [
            (1, entry * (1.0 + self.config.take_profit_1_pct / 100.0), 33.0),
            (2, entry * (1.0 + self.config.take_profit_2_pct / 100.0), 33.0),
            (3, entry * (1.0 + self.config.take_profit_3_pct / 100.0), 34.0),
        ]
        atr = float(self._atr.value) if self._atr.initialized else 0.0
        for tier, tp, pct in tiers:
            if tier not in self._tp_hit and high >= tp:
                self._tp_hit.add(tier)
                self._partial_close(pct)
                if self.config.trail_for_tp:
                    offset = atr * (0.5 if tier == 1 else tier * 0.5)
                    self._trail_stop = max(self._trail_stop, high - offset)

    def _manage_short_tps(self, entry: float, high: float, low: float) -> None:
        tiers = [
            (1, entry * (1.0 - self.config.take_profit_1_pct / 100.0), 33.0),
            (2, entry * (1.0 - self.config.take_profit_2_pct / 100.0), 33.0),
            (3, entry * (1.0 - self.config.take_profit_3_pct / 100.0), 34.0),
        ]
        atr = float(self._atr.value) if self._atr.initialized else 0.0
        for tier, tp, pct in tiers:
            if tier not in self._tp_hit and low <= tp:
                self._tp_hit.add(tier)
                self._partial_close(pct)
                if self.config.trail_for_tp:
                    offset = atr * (0.5 if tier == 1 else tier * 0.5)
                    candidate = low + offset
                    self._trail_stop = candidate if self._trail_stop <= 0.0 else min(self._trail_stop, candidate)

    def _partial_close(self, qty_percent: float) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions or self._entry_qty <= 0.0 or self.instrument is None:
            return
        pos = positions[0]
        remaining = abs(float(pos.quantity))
        raw = min(self._entry_qty * qty_percent / 100.0, remaining)
        try:
            qty = self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return
        if qty is None or float(qty) <= 0.0:
            return
        side = OrderSide.SELL if pos.is_long else OrderSide.BUY
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
                reduce_only=True,
            ),
        )

    def _advance(self, bar: Bar, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        self._fast_ma.update_raw(close)
        self._slow_ma.update_raw(close)
        self._vol_ma.update_raw(volume)
        self._rsi.update_raw(close)
        self._atr.handle_bar(bar)

        long_cond = short_cond = False
        if (
            self._prev_fast is not None
            and self._prev_slow is not None
            and self._fast_ma.initialized
            and self._slow_ma.initialized
            and self._vol_ma.initialized
            and self._rsi.initialized
        ):
            fast = float(self._fast_ma.value)
            slow = float(self._slow_ma.value)
            rsi_val = float(self._rsi.value)
            vol_spike = volume > float(self._vol_ma.value) * float(self.config.vol_multiplier)
            long_setup = crossed_over(self._prev_fast, self._prev_slow, fast, slow) and rsi_val < 70.0
            short_setup = crossed_under(self._prev_fast, self._prev_slow, fast, slow) and rsi_val > 30.0
            if trade:
                long_cond = long_setup
                short_cond = short_setup
                if long_setup and vol_spike:
                    self._spike_volume = volume
                    self._spike_price = close
                    self._direction = 1
                elif short_setup and vol_spike:
                    self._spike_volume = volume
                    self._spike_price = close
                    self._direction = -1

        if self._fast_ma.initialized and self._slow_ma.initialized:
            self._prev_fast = float(self._fast_ma.value)
            self._prev_slow = float(self._slow_ma.value)

        return long_cond, short_cond

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self._entry_qty = float(quantity)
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

    def _fill_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _loss_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._fill_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._fast_ma.reset()
        self._slow_ma.reset()
        self._vol_ma.reset()
        self._rsi.reset()
        self._atr.reset()
        self._prev_fast = self._prev_slow = None
        self._spike_volume = self._spike_price = None
        self._direction = 0
        self._tp_hit.clear()
        self._trail_stop = 0.0
        self._entry_qty = 0.0
