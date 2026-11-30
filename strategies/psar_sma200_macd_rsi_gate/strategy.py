from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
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


STRATEGY_SLUG = "psar-sma200-macd-rsi-gate"


class _MacdLine:
    def __init__(self, fast_period: int, slow_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self.line = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized

    def update_raw(self, close: float) -> None:
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        if self.initialized:
            self.line = float(self.fast.value) - float(self.slow.value)

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.line = 0.0


class _ParabolicSar:
    def __init__(self, start: float, increment: float, maximum: float) -> None:
        self.start = start
        self.increment = increment
        self.maximum = maximum
        self.value: float | None = None
        self._up = True
        self._ep: float | None = None
        self._af = start
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_high is None:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return
        if self.value is None:
            self._up = close >= self._prev_close
            self.value = min(self._prev_low, low) if self._up else max(self._prev_high, high)
            self._ep = max(self._prev_high, high) if self._up else min(self._prev_low, low)
        else:
            assert self._ep is not None
            candidate = self.value + self._af * (self._ep - self.value)
            if self._up:
                candidate = min(candidate, self._prev_low, low)
                if low < candidate:
                    self._up = False
                    candidate = self._ep
                    self._ep = low
                    self._af = self.start
                elif high > self._ep:
                    self._ep = high
                    self._af = min(self.maximum, self._af + self.increment)
            else:
                candidate = max(candidate, self._prev_high, high)
                if high > candidate:
                    self._up = True
                    candidate = self._ep
                    self._ep = high
                    self._af = self.start
                elif low < self._ep:
                    self._ep = low
                    self._af = min(self.maximum, self._af + self.increment)
            self.value = candidate
        self._prev_high, self._prev_low, self._prev_close = high, low, close

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def reset(self) -> None:
        self.value = None
        self._up = True
        self._ep = None
        self._af = self.start
        self._prev_high = None
        self._prev_low = None
        self._prev_close = None


class PsarSma200MacdRsiGateConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_length: PositiveInt = 200
    fast_ema: PositiveInt = 12
    slow_ema: PositiveInt = 26
    macd_signal: PositiveInt = 9
    rsi_length: PositiveInt = 7
    rsi_threshold: PositiveFloat = 50.0
    sar_start: PositiveFloat = 0.02
    sar_increment: PositiveFloat = 0.02
    sar_maximum: PositiveFloat = 0.2
    allow_long: bool = True
    allow_short: bool = False
    quick_exit: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class PsarSma200MacdRsiGate(Strategy):
    """PSAR + SMA200 + MACD zero + RSI threshold gate entries.

    FMZ index 3136 — Dual-Breakthrough-Moving-Average-Trading-Strategy.md. Long
    when close above PSAR, SMA200, MACD line >= 0, and RSI >= threshold; short
    is the mirror when enabled. Default closes long on opposite sell signal, not
    on signal drop (``quick_exit=false``). Bar TF: source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot. With shorts
    enabled, an entry against an open position closes reduce-only first and opens
    only in ``on_position_closed`` once flat with nothing pending. The source has no
    loss exit, so ``stop_loss_pct`` closes when a completed bar breaches that distance
    from the actual average entry (also after a restart); a net position without a
    strategy position record is closed. Risk exits latch until flat with nothing
    pending. The RSI indicator reports 0-1 while ``rsi_threshold`` is on the 0-100
    scale; that comparison is kept unchanged.
    """

    def __init__(self, config: PsarSma200MacdRsiGateConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not config.allow_long and not config.allow_short:
            raise ValueError("allow_long and allow_short cannot both be false")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._psar = _ParabolicSar(
            float(config.sar_start),
            float(config.sar_increment),
            float(config.sar_maximum),
        )
        self._sma = SimpleMovingAverage(int(config.ma_length))
        self._macd = _MacdLine(int(config.fast_ema), int(config.slow_ema))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        flags = self._advance(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if flags is None or self._has_pending():
            return

        buy, sell = flags
        close = bar.close.as_double()
        cfg = self.config
        close_long = is_long and cfg.allow_long and ((not buy) if cfg.quick_exit else sell)
        close_short = is_short and cfg.allow_short and ((not sell) if cfg.quick_exit else buy)
        still_long = is_long and not close_long
        still_short = is_short and not close_short
        want: OrderSide | None = None
        if cfg.allow_long and buy and not still_long:
            want = OrderSide.BUY
        elif cfg.allow_short and sell and not still_short:
            want = OrderSide.SELL

        if want is not None and (
            (want == OrderSide.BUY and is_short) or (want == OrderSide.SELL and is_long)
        ):
            self._flip(want, close)
            return
        if close_long or close_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        if want is not None:
            self._enter(want, close)

    def _advance(self, bar: Bar) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._psar.update(high, low, close)
        self._sma.update_raw(close)
        self._macd.update_raw(close)
        self._rsi.update_raw(close)
        if (
            not self._psar.initialized
            or not self._sma.initialized
            or not self._macd.initialized
            or not self._rsi.initialized
        ):
            return None
        psar = self._psar.value
        assert psar is not None
        sma = float(self._sma.value)
        macd = float(self._macd.line)
        rsi = float(self._rsi.value)
        th = float(self.config.rsi_threshold)
        buy = close > psar and close > sma and macd >= 0.0 and rsi >= th
        sell = close < psar and close < sma and macd <= 0.0 and rsi <= th
        return buy, sell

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

    def _open_deferred(self, side: OrderSide, price: float) -> None:
        self._enter(side, price)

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
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open_deferred(side, price)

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
        self._psar.reset()
        self._sma.reset()
        self._macd.reset()
        self._rsi.reset()
        self._exit_pending = False
        self._deferred_entry = None
