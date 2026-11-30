from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, RelativeStrengthIndex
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

STRATEGY_SLUG = "supertrend-rs-rsi-filter-bracket-long"


class _ClassicSuperTrend:
    def __init__(self, multiplier: float) -> None:
        self.multiplier = multiplier
        self.line: float | None = None
        self.direction: float | None = None
        self._up: float | None = None
        self._down: float | None = None
        self._trend = 1
        self._prev_close: float | None = None

    def update(self, high: float, low: float, close: float, atr: float) -> None:
        raw_up = (high + low) / 2.0 - self.multiplier * atr
        raw_down = (high + low) / 2.0 + self.multiplier * atr
        if self._up is None or self._down is None:
            prior_up, prior_down, prior_trend = raw_up, raw_down, self._trend
            self._up, self._down = raw_up, raw_down
        else:
            prior_up, prior_down, prior_trend = self._up, self._down, self._trend
            prev_close = close if self._prev_close is None else self._prev_close
            self._up = max(raw_up, prior_up) if prev_close > prior_up else raw_up
            self._down = min(raw_down, prior_down) if prev_close < prior_down else raw_down
        if prior_trend == -1 and close > prior_down:
            self._trend = 1
        elif prior_trend == 1 and close < prior_up:
            self._trend = -1
        self._prev_close = close
        self.line = self._down if self._trend == -1 else self._up
        self.direction = -1.0 if self._trend == 1 else 1.0

    @property
    def initialized(self) -> bool:
        return self.line is not None and self.direction is not None

    def reset(self) -> None:
        self.line = self.direction = self._up = self._down = self._prev_close = None
        self._trend = 1


class SupertrendRsRsiFilterBracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_length: PositiveInt = 10
    atr_multiplier: PositiveFloat = 3.0
    rs_period: PositiveInt = 55
    rsi_period: PositiveInt = 14
    rsi_threshold: PositiveFloat = 60.0
    stop_loss_pct: PositiveFloat = 2.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SupertrendRsRsiFilterBracketLong(Strategy):
    """Supertrend, RS percentile, and RSI filter long with percent stop.

    FMZ index 3514 (Dynamic-Trend-Following-Strategy-Based-on-Relative-Strength-and-RSI.md).
    Pine names the first ``ta.supertrend`` return ``supertrendDirection`` but that slot is
    the line; trend uses the second slot (``-1`` uptrend, ``1`` downtrend). Port compares
    ``direction`` so uptrend matches strategy intent. Long when direction<0, RS>0,
    RSI>threshold; close when any two of direction>0, RS<=0, RSI<threshold; percent stop
    from avg entry. Long-only. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    2026-08-14 review: use Pine direction enum, not line>0.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (``order_fraction`` replaces ``notional_fraction``). The source
    close-based ``stop_loss_pct`` stop uses the actual average entry price (also after a
    restart); a long without a strategy position record is closed, and the stop latches
    (cancel open orders, keep closing reduce-only) until flat with nothing pending. The
    Nautilus RSI value is on a 0-1 scale while ``rsi_threshold`` is 0-100; this port keeps
    that comparison unchanged (owner decision), so the default RSI entry filter never passes.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, restart protection and exit
    latch.
    """

    def __init__(self, config: SupertrendRsRsiFilterBracketLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple | None = None
        rs_len = int(config.rs_period)
        self._closes: deque[float] = deque(maxlen=rs_len)
        self._rsi = RelativeStrengthIndex(int(config.rsi_period), ma_type=MovingAverageType.WILDER)
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._supertrend = _ClassicSuperTrend(float(config.atr_multiplier))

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
        state = self._advance(bar, trade=True)
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        stop_hit = is_long and self._stop_hit(close)
        if self._exit_pending or stop_hit:
            if self._latch_exit(is_long):
                return
            is_long = False
        if state is None:
            return
        if is_long and state["exit"]:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending():
            return
        if state["buy"] and not is_long:
            self._enter(OrderSide.BUY, close)

    def _relative_strength(self) -> float | None:
        rs_len = int(self.config.rs_period)
        if len(self._closes) < rs_len:
            return None
        window = list(self._closes)
        lo = min(window)
        hi = max(window)
        if hi <= lo:
            return 0.0
        return (window[-1] - lo) / (hi - lo) * 100.0

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._closes.append(close)
        self._rsi.update_raw(close)
        self._atr.handle_bar(bar)
        if self._atr.initialized:
            self._supertrend.update(high, low, close, float(self._atr.value))
        rs = self._relative_strength()
        if (
            rs is None
            or not self._rsi.initialized
            or not self._supertrend.initialized
            or self._supertrend.direction is None
        ):
            return None
        direction = float(self._supertrend.direction)
        rsi = float(self._rsi.value)
        threshold = float(self.config.rsi_threshold)
        buy = direction < 0.0 and rs > 0.0 and rsi > threshold
        exit1 = direction > 0.0
        exit2 = rs <= 0.0
        exit3 = rsi < threshold
        exit_count = sum((exit1, exit2, exit3))
        exit_sig = exit_count >= 2
        if not trade:
            return None
        return {"buy": buy, "exit": exit_sig}

    def _stop_hit(self, close: float) -> bool:
        """Source close-based percent stop from the actual average entry price."""
        entry = self._position_avg()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        return close * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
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

    def _position_avg(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._closes.clear()
        self._rsi.reset()
        self._atr.reset()
        self._supertrend.reset()
