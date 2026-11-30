from __future__ import annotations

from collections import deque
from datetime import timedelta
from statistics import pstdev

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "zscore-rsi-supertrend-switch"


class _ClassicSuperTrend:
    def __init__(self, multiplier: float) -> None:
        self.multiplier = multiplier
        self.up: float | None = None
        self.down: float | None = None
        self.trend = 1
        self.prev_close: float | None = None

    def update(self, high: float, low: float, close: float, atr: float) -> None:
        raw_up = (high + low) / 2.0 - self.multiplier * atr
        raw_down = (high + low) / 2.0 + self.multiplier * atr
        if self.up is None or self.down is None:
            prior_up, prior_down, prior_trend = raw_up, raw_down, self.trend
            self.up, self.down = raw_up, raw_down
        else:
            prior_up, prior_down, prior_trend = self.up, self.down, self.trend
            prev_close = close if self.prev_close is None else self.prev_close
            self.up = max(raw_up, prior_up) if prev_close > prior_up else raw_up
            self.down = min(raw_down, prior_down) if prev_close < prior_down else raw_down
        if prior_trend == -1 and close > prior_down:
            self.trend = 1
        elif prior_trend == 1 and close < prior_up:
            self.trend = -1
        self.prev_close = close

    @property
    def pine_direction(self) -> int:
        """Pine ``ta.supertrend`` direction: ``-1`` uptrend, ``+1`` downtrend."""
        return -1 if self.trend == 1 else 1

    def reset(self) -> None:
        self.up = self.down = self.prev_close = None
        self.trend = 1


class ZscoreRsiSupertrendSwitchConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    zscore_length: PositiveInt = 75
    z_long_threshold: PositiveFloat = 1.1
    z_short_threshold: float = -1.1
    rsi_length: PositiveInt = 14
    rsi_long_min: PositiveFloat = 60.0
    rsi_short_max: PositiveFloat = 40.0
    atr_period: PositiveInt = 11
    atr_multiplier: PositiveFloat = 2.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class ZscoreRsiSupertrendSwitch(Strategy):
    """Z-score plus RSI entries filtered by Pine SuperTrend direction.

    FMZ index 2955 — 基于Z分数和超级趋势的动态交易策略多空切换系统-Z-Score-and-Supertrend-Based-Dynamic-Trading-Strategy-Long-Short-Switching-System.md.
    Long when ``z >= 1.1``, RSI ``> 60``, and Pine ``direction < 0``; short when
    ``z <= -1.1``, RSI ``< 40``, and ``direction > 0``. Population ``ta.stdev`` and
    Wilder RSI. Entries flip stance; source had no explicit exits.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A flip closes the open
    position reduce-only first and opens only in ``on_position_closed`` once flat with
    no pending orders. A ``stop_loss_pct`` stop from the actual average fill
    (``avg_px_open``) is checked on completed bars; it cancels open orders and closes
    reduce-only, latched until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    percent loss exit from avg_px_open and exit latch.
    """

    def __init__(self, config: ZscoreRsiSupertrendSwitchConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        z_len = int(config.zscore_length)
        self._sma = SimpleMovingAverage(z_len)
        self._closes: deque[float] = deque(maxlen=z_len)
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self.atr = AverageTrueRange(int(config.atr_period), ma_type=MovingAverageType.WILDER)
        self._supertrend = _ClassicSuperTrend(float(config.atr_multiplier))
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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar)
        trade_id = self.config.instrument_id
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        close = bar.close.as_double()
        entry: tuple[OrderSide, float] | None = None
        if self.config.allow_long and long_sig and not is_long:
            entry = (OrderSide.BUY, close)
        elif self.config.allow_short and short_sig and not is_short:
            entry = (OrderSide.SELL, close)
        if entry is None:
            return
        if in_position:
            # Close reduce-only first; the new side opens only once actually flat.
            self._deferred_entry = entry
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(*entry)

    def _advance(self, bar: Bar) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high, low = bar.high.as_double(), bar.low.as_double()
        self._sma.update_raw(close)
        self._closes.append(close)
        self._rsi.update_raw(close)
        self.atr.update_raw(high, low, close)
        if (
            not self._sma.initialized
            or len(self._closes) < int(self.config.zscore_length)
            or not self._rsi.initialized
            or not self.atr.initialized
        ):
            return None
        stdev = pstdev(self._closes)
        z = 0.0 if stdev <= 0.0 else (close - self._sma.value) / stdev
        self._supertrend.update(high, low, close, self.atr.value)
        direction = self._supertrend.pine_direction
        long_sig = (
            z >= float(self.config.z_long_threshold)
            and self._rsi.value > float(self.config.rsi_long_min)
            and direction < 0
        )
        short_sig = (
            z <= float(self.config.z_short_threshold)
            and self._rsi.value < float(self.config.rsi_short_max)
            and direction > 0
        )
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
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
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._sma.reset()
        self._closes.clear()
        self._rsi.reset()
        self.atr.reset()
        self._supertrend.reset()
        self._exit_pending = False
        self._deferred_entry = None
