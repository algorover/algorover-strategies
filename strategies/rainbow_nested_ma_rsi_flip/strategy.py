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

UP, DOWN, SIDE = 1, -1, 0


class _Sma:
    def __init__(self, period: int) -> None:
        self._period = period
        self._values: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self._period:
            self.value = None
            return None
        self.value = sum(self._values) / self._period
        return self.value

    def reset(self) -> None:
        self._values.clear()
        self.value = None


class _Ema:
    """Pine ``ema`` / ``ta.ema``: SMA-seeded exponential moving average."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._alpha = 2.0 / (period + 1.0)
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self._period:
                return None
            self.value = sum(self._seed) / self._period
            self._seed.clear()
            return self.value
        self.value = self._alpha * value + (1.0 - self._alpha) * self.value
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


def _make_ma(period: int, *, use_ema: bool) -> _Sma | _Ema:
    return _Ema(period) if use_ema else _Sma(period)


class _Rsi:
    def __init__(self, period: int) -> None:
        self._period = period
        self._avg_gain = _Rma(period)
        self._avg_loss = _Rma(period)
        self._prev: float | None = None
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        if self._prev is None:
            self._prev = close
            return None
        delta = close - self._prev
        self._prev = close
        ag = self._avg_gain.update(max(delta, 0.0))
        al = self._avg_loss.update(max(-delta, 0.0))
        if ag is None or al is None:
            return None
        if al == 0.0:
            self.value = 100.0
            return self.value
        self.value = 100.0 - 100.0 / (1.0 + ag / al)
        return self.value

    def reset(self) -> None:
        self._avg_gain.reset()
        self._avg_loss.reset()
        self._prev = None
        self.value = None


class _Rma:
    def __init__(self, period: int) -> None:
        self._period = period
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self._period:
                return None
            self.value = sum(self._seed) / self._period
            self._seed.clear()
            return self.value
        self.value = (self.value * (self._period - 1) + value) / self._period
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


STRATEGY_SLUG = "rainbow-nested-ma-rsi-flip"


def _validate_managed(config) -> None:
    if config.leverage < 1.0:
        raise ValueError("leverage must be >= 1")
    if config.max_total_exposure_fraction > 1.0:
        raise ValueError("max_total_exposure_fraction must be <= 1")
    if config.order_fraction > config.max_total_exposure_fraction:
        raise ValueError("order_fraction exceeds exposure envelope")
    if not 0.1 <= config.stop_loss_pct < 100.0:
        raise ValueError("stop_loss_pct must be at least 0.1 and below 100")


class RainbowNestedMaRsiFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_length: PositiveInt = 12
    nest_length: PositiveInt = 3
    use_ema: bool = False
    rsi_filter: bool = True
    rsi_over_length: PositiveInt = 12
    rsi_overbought: PositiveFloat = 65.0
    rsi_oversold: PositiveFloat = 35.0
    rsi_mid_length: PositiveInt = 9
    rsi_mid_upper: PositiveFloat = 56.0
    rsi_mid_lower: PositiveFloat = 44.0
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 90


class RainbowNestedMaRsiFlip(Strategy):
    """Seven nested MAs: enter on trop/bottom flip, exit on sideways; dual RSI filter.

    FMZ index 4576 (彩虹均线交易策略Rainbow-Moving-Average-Trading-Strategy.md).
    ma1 is SMA(hlc3, 12); ma2..ma7 are SMA of the previous MA with length 3.
    Up when ma1 is the rainbow max, down when it is the min, else sideways.
    Buy/sell on direction change; close when the rainbow turns sideways or the
    RSI filter blocks a change. Source ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``.

    Changelog:
    - 2026-08-19: Wire ``use_ema`` to Pine ``rb_type`` SMA/EMA for all seven MAs.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    ``notional_fraction`` balance allocation). An opposite signal closes the open
    position reduce-only first and defers the new entry until ``on_position_closed``
    proves the account flat with no pending orders. The added ``stop_loss_pct`` loss
    exit (not in the source) closes reduce-only when a completed bar breaches the
    percentage from the actual average entry price, then latches (cancel open orders,
    keep closing) until flat with nothing pending; it is restart-safe because it reads
    ``avg_px_open`` from the cache.
    """

    def __init__(self, config: RainbowNestedMaRsiFlipConfig) -> None:
        super().__init__(config)
        _validate_managed(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        nest = int(config.nest_length)
        use_ema = bool(config.use_ema)
        self._ma1 = _make_ma(int(config.ma_length), use_ema=use_ema)
        self._nested = [_make_ma(nest, use_ema=use_ema) for _ in range(6)]
        self._rsi_over = _Rsi(int(config.rsi_over_length))
        self._rsi_mid = _Rsi(int(config.rsi_mid_length))
        self._prev_rsi_mid: float | None = None
        self._prev_dir = SIDE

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        state = self._advance(bar)
        long_sig = bool(state and state["buy"])
        short_sig = bool(state and state["sell"])
        exit_sig = bool(state and (state["exit"] or state["filter"]))
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if exit_sig and in_position and not self._has_pending():
            # Rainbow turned sideways (or the RSI filter blocked a change): flatten only.
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending() or (not long_sig and not short_sig):
            return
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        else:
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
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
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

    def _advance(self, bar: Bar) -> dict[str, float | bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        hlc3 = (high + low + close) / 3.0
        ma1 = self._ma1.update(hlc3)
        values: list[float] = []
        src: float | None = ma1
        if ma1 is not None:
            values.append(ma1)
        for sma in self._nested:
            if src is None:
                return None
            src = sma.update(src)
            if src is None:
                return None
            values.append(src)
        if len(values) < 7:
            return None
        rsi1 = self._rsi_over.update(close)
        prev_mid = self._prev_rsi_mid
        rsi2 = self._rsi_mid.update(close)
        if rsi1 is None or rsi2 is None:
            return None
        self._prev_rsi_mid = rsi2
        rb_max = max(values)
        rb_min = min(values)
        if values[0] == rb_max:
            direction = UP
        elif values[0] == rb_min:
            direction = DOWN
        else:
            direction = SIDE
        prev_dir = self._prev_dir
        self._prev_dir = direction
        rsi_ok = False
        if prev_mid is not None:
            in_band = rsi1 > float(self.config.rsi_oversold) and rsi1 < float(
                self.config.rsi_overbought
            )
            mid_out = prev_mid < float(self.config.rsi_mid_lower) or prev_mid > float(
                self.config.rsi_mid_upper
            )
            rsi_ok = in_band and mid_out
        to_up = prev_dir != UP and direction == UP
        to_down = prev_dir != DOWN and direction == DOWN
        to_side = prev_dir != SIDE and direction == SIDE
        use_filter = bool(self.config.rsi_filter)
        buy = to_up if not use_filter else (to_up and rsi_ok)
        sell = to_down if not use_filter else (to_down and rsi_ok)
        exit_now = to_side
        blocked = use_filter and prev_dir != direction and not buy and not sell and not exit_now
        return {
            "buy": buy,
            "sell": sell,
            "exit": exit_now,
            "filter": blocked,
            "close": close,
        }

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
        self._ma1.reset()
        for sma in self._nested:
            sma.reset()
        self._rsi_over.reset()
        self._rsi_mid.reset()
        self._prev_rsi_mid = None
        self._prev_dir = SIDE
