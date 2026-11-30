from __future__ import annotations

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "vortex-rsi-breakout-bracket-long"


def _true_range(high: float, low: float, prev_close: float | None) -> float:
    if prev_close is None:
        return high - low
    return max(high - low, abs(high - prev_close), abs(low - prev_close))


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _WilderRsi:
    def __init__(self, length: int) -> None:
        self._length = length
        self._seed_gains: deque[float] = deque(maxlen=length)
        self._seed_losses: deque[float] = deque(maxlen=length)
        self._prev_sample: float | None = None
        self._avg_gain: float | None = None
        self._avg_loss: float | None = None
        self.value: float | None = None

    def update(self, sample: float) -> None:
        if self._prev_sample is None:
            self._prev_sample = sample
            return
        change = sample - self._prev_sample
        self._prev_sample = sample
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._avg_gain is None or self._avg_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self._length:
                return
            self._avg_gain = sum(self._seed_gains) / self._length
            self._avg_loss = sum(self._seed_losses) / self._length
        else:
            weight = self._length - 1
            self._avg_gain = (self._avg_gain * weight + gain) / self._length
            self._avg_loss = (self._avg_loss * weight + loss) / self._length
        if self._avg_loss == 0.0:
            self.value = 100.0 if self._avg_gain and self._avg_gain > 0.0 else 50.0
        else:
            rs = self._avg_gain / self._avg_loss
            self.value = 100.0 - 100.0 / (1.0 + rs)

    def reset(self) -> None:
        self._seed_gains.clear()
        self._seed_losses.clear()
        self._prev_sample = None
        self._avg_gain = None
        self._avg_loss = None
        self.value = None


class VortexRsiBreakoutBracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    vortex_period: PositiveInt = 14
    rsi_period: PositiveInt = 14
    rsi_exit_level: PositiveFloat = 70.0
    stop_loss_pct: PositiveFloat = 7.0
    take_profit_pct: PositiveFloat = 16.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 30


class VortexRsiBreakoutBracketLong(Strategy):
    """Vortex VIP/VIM breakout long with RSI exit and percent brackets.

    FMZ index 4880 (Vortex-and-RSI-Stock-Long-only-Trading-Strategy.md). Executable
    Pine enters long on ``crossover(VIP,VIM)`` with ``close >= high[1]``; closes on
    Vortex reversal with ``close <= low[1]``, ``crossunder(RSI,70)``, or account-scaled
    stop/take-profit thresholds. Dollar PnL exits are approximated with entry-price
    percent brackets using the same input percentages. RSI uses ``(H+L+C+O)/4``.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    V3: opening size is ``order_fraction`` of ``initial_capital`` x ``leverage`` under the
    Runtime exposure cap. The percent stop latches reduce-only closes until flat; a same-bar
    re-entry after an exit opens only once actually flat with nothing pending.
    """

    def __init__(self, config: VortexRsiBreakoutBracketLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        period = int(config.vortex_period)
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry = None
        self.signal_bar_type = config.bar_type
        self._vmp: deque[float] = deque(maxlen=period)
        self._vmm: deque[float] = deque(maxlen=period)
        self._str_vals: deque[float] = deque(maxlen=period)
        self._rsi = _WilderRsi(int(config.rsi_period))
        self._prev_vip: float | None = None
        self._prev_vim: float | None = None
        self._prev_rsi: float | None = None
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None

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
            self._advance(bar=data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred re-entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signals = self._advance(bar=bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        entry = self._entry_price() if is_long else None
        # Percent stop from the actual average fill; a net position without a strategy
        # position record (restart) is exited rather than held unprotected.
        stop_hit = is_long and (
            entry is None or low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(is_long):
                return
            is_long = False
        if signals is None or self._has_pending():
            return

        if is_long:
            target_hit = high * 100.0 >= entry * (100.0 + float(self.config.take_profit_pct))
            if target_hit or signals["exit"]:
                if signals["entry"]:
                    # Source re-enters on the same bar; open only once actually flat.
                    self._deferred_entry = (OrderSide.BUY, close)
                self.close_all_positions(trade_id, reduce_only=True)
            return

        if signals["entry"]:
            self._enter(OrderSide.BUY, close)

    def _advance(self, *, bar: Bar, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        prev_high = self._prev_high
        prev_low = self._prev_low
        prev_close = self._prev_close

        if prev_high is None or prev_low is None:
            self._stash_bar(high, low, close)
            return None

        self._vmp.append(abs(high - prev_low))
        self._vmm.append(abs(low - prev_high))
        self._str_vals.append(_true_range(high, low, prev_close))
        total_price = (high + low + close + open_) / 4.0
        self._rsi.update(total_price)

        period = int(self.config.vortex_period)
        if len(self._str_vals) < period or self._rsi.value is None:
            self._stash_bar(high, low, close)
            return None

        str_sum = sum(self._str_vals)
        if str_sum <= 0.0:
            self._stash_bar(high, low, close)
            return None
        vip = sum(self._vmp) / str_sum
        vim = sum(self._vmm) / str_sum
        rsi = self._rsi.value

        entry = exit_sig = False
        if trade and self._prev_vip is not None and self._prev_vim is not None and self._prev_rsi is not None:
            entry = (
                _crossed_over(self._prev_vip, self._prev_vim, vip, vim)
                and close >= prev_high
            )
            vortex_exit = (
                _crossed_over(self._prev_vim, self._prev_vip, vim, vip)
                and close <= prev_low
            )
            rsi_exit = _crossed_under(
                self._prev_rsi,
                float(self.config.rsi_exit_level),
                rsi,
                float(self.config.rsi_exit_level),
            )
            exit_sig = vortex_exit or rsi_exit

        self._prev_vip = vip
        self._prev_vim = vim
        self._prev_rsi = rsi
        self._stash_bar(high, low, close)
        return {"entry": entry, "exit": exit_sig}

    def _stash_bar(self, high: float, low: float, close: float) -> None:
        self._prev_high = high
        self._prev_low = low
        self._prev_close = close

    def _entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._on_flat()
        if self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

    def _on_flat(self) -> None:
        """Hook for clearing per-position state once the position is closed."""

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._vmp.clear()
        self._vmm.clear()
        self._str_vals.clear()
        self._rsi.reset()
        self._prev_vip = None
        self._prev_vim = None
        self._prev_rsi = None
        self._prev_high = None
        self._prev_low = None
        self._prev_close = None
