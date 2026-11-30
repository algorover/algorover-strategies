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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "kama-htf-flip-pct-target"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _PineKama:
    """Kaufman AMA per FMZ index 5765 Pine (ER period 10, fast 5, slow 50)."""

    def __init__(self, er_length: int, fast_length: int, slow_length: int) -> None:
        self._er_length = er_length
        self._fast = 2.0 / (fast_length + 1.0)
        self._slow = 2.0 / (slow_length + 1.0)
        self._closes: deque[float] = deque(maxlen=er_length + 1)
        self._noise: deque[float] = deque(maxlen=er_length)
        self.value = 0.0
        self._ready = False

    def update(self, close: float) -> float | None:
        if self._closes:
            self._noise.append(abs(close - self._closes[-1]))
        self._closes.append(close)
        if len(self._noise) < self._er_length:
            return None
        signal = abs(close - self._closes[0])
        noise = sum(self._noise)
        er = signal / noise if noise != 0.0 else 0.0
        sc = pow(er * (self._fast - self._slow) + self._slow, 2)
        prev = self.value if self._ready else close
        self.value = prev + sc * (close - prev)
        self._ready = True
        return self.value

    @property
    def initialized(self) -> bool:
        return self._ready

    def reset(self) -> None:
        self._closes.clear()
        self._noise.clear()
        self.value = 0.0
        self._ready = False


class KamaHtfFlipPctTargetConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf_bar_spec: str = "1-HOUR-LAST-EXTERNAL"
    kama_er_length: PositiveInt = 10
    kama_fast_length: PositiveInt = 5
    kama_slow_length: PositiveInt = 50
    take_profit_pct: PositiveFloat = 10.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class KamaHtfFlipPctTarget(Strategy):
    """HTF KAMA cross flip with percent take-profit target.

    FMZ index 5765 (高频翻转百分比追踪动量策略-High-Frequency-Flip-Percentage-Tracking-Momentum-Strategy.md).
    ``request.security(..., \"60\", pine_kama(close))`` on chart crosses flips stance; take profit
    when balance grows ``take_profit_pct`` (Pine default 10), mapped to
    ``entry * (1 ± take_profit_pct / (100 * leverage * order_fraction))``. Chart execution
    ``period: 1d`` with narrative 15m → ``15-MINUTE-LAST-EXTERNAL``; HTF KAMA on
    ``1-HOUR-LAST-EXTERNAL``. Pine balance/90% sizing → managed ``order_fraction``.
    Review 2026-08-21: balance-scaled TP target (was flat 10% price move).

    Managed runtime: opening orders go only through the shared capital-fraction
    decision with the Runtime exposure snapshot. A flip or a take-profit followed by
    a signal closes the open position reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: KamaHtfFlipPctTargetConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.htf_bar_type = BarType.from_str(
            f"{config.instrument_id}-{config.htf_bar_spec}",
        )
        self._kama = _PineKama(
            int(config.kama_er_length),
            int(config.kama_fast_length),
            int(config.kama_slow_length),
        )
        self._prev_close: float | None = None
        self._prev_kama: float | None = None
        self._htf_kama = 0.0
        self._entry_price = 0.0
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
        self.request_bars(self.htf_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.htf_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            if data.bar_type == self.htf_bar_type:
                self._update_htf_kama(data)
            elif data.bar_type == self.signal_bar_type:
                self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.htf_bar_type:
            self._update_htf_kama(bar)
            return
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_sig, short_sig = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )):
            self._entry_price = 0.0
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        tp_move = float(self.config.take_profit_pct) / (
            100.0 * float(self.config.leverage) * float(self.config.order_fraction)
        )
        side = None
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL

        take_profit = (
            is_long and self._entry_price > 0.0 and close >= self._entry_price * (1.0 + tp_move)
        ) or (
            is_short and self._entry_price > 0.0 and close <= self._entry_price * (1.0 - tp_move)
        )
        if take_profit:
            self._entry_price = 0.0
            side = OrderSide.BUY if long_sig else OrderSide.SELL if short_sig else None
            if side is not None:
                # Re-entry after the take-profit waits for the close to complete.
                self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if self._has_pending() or side is None:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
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
        """Percent stop from the actual average fill; a missing record fails closed."""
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

    def _update_htf_kama(self, bar: Bar) -> None:
        kama = self._kama.update(bar.close.as_double())
        if kama is not None:
            self._htf_kama = kama

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        long_sig = short_sig = False
        kama = self._htf_kama
        if (
            trade
            and self._kama.initialized
            and self._prev_close is not None
            and self._prev_kama is not None
        ):
            long_sig = _crossed_over(self._prev_close, self._prev_kama, close, kama)
            short_sig = _crossed_under(self._prev_close, self._prev_kama, close, kama)
        self._prev_close = close
        if self._kama.initialized:
            self._prev_kama = kama
        return long_sig, short_sig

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
            self._entry_price = price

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
        self.unsubscribe_bars(self.htf_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._kama.reset()
        self._prev_close = None
        self._prev_kama = None
        self._htf_kama = 0.0
        self._entry_price = 0.0
