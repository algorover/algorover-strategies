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


STRATEGY_SLUG = "sha-reverse-close-trend-bracket"


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _HeikinAshiState:
    def __init__(self) -> None:
        self.prev_ha_open: float | None = None
        self.prev_ha_close: float | None = None

    def update(self, open_: float, high: float, low: float, close: float) -> tuple[float, float]:
        ha_close = (open_ + high + low + close) / 4.0
        if self.prev_ha_open is None or self.prev_ha_close is None:
            ha_open = (open_ + close) / 2.0
        else:
            ha_open = (self.prev_ha_open + self.prev_ha_close) / 2.0
        self.prev_ha_open = ha_open
        self.prev_ha_close = ha_close
        return ha_open, ha_close


class ShaReverseCloseTrendBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    smoothing_period: PositiveInt = 2
    long_stop_loss_pct: PositiveFloat = 0.01
    short_stop_loss_pct: PositiveFloat = 0.01
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class ShaReverseCloseTrendBracket(Strategy):
    """Smoothed reverse-close crossover flip with percent stop bracket.

    FMZ index 3390 (Smoothed-Heikin-Ashi-Trend-Following-Strategy.md). Long on
    ``crossover(close, smoothedReverseClose)``, short on crossunder; 1% stop from
    entry average. Heikin-Ashi reverse-close uses ordinary OHLC HA approximation on
    the same bar. Source ``period: 10m`` → ``1-HOUR-LAST-EXTERNAL`` (Binance has no
    10m); ``smoothing_period`` rescaled ``10 * 10/60 ≈ 2`` bars for equivalent
    lookback. Pine ``stop=`` entries treated as signal-bar market fills.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing replaces
    ``notional_fraction`` of the account balance; flips close reduce-only first and
    open only once flat; the percent stop latches reduce-only closes and is rebuilt
    from the average fill when a position has no recorded stop (restart).
    """

    def __init__(self, config: ShaReverseCloseTrendBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        for name in ("long_stop_loss_pct", "short_stop_loss_pct"):
            if not 0.001 <= float(getattr(config, name)) < 1.0:
                raise ValueError(f"{name} must be in [0.001, 1)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ha = _HeikinAshiState()
        self._reverse_history: deque[float] = deque(maxlen=int(config.smoothing_period))
        self._prev_close: float | None = None
        self._prev_line: float | None = None
        self._stop_price = 0.0
        self._stop_side = 0
        self._exit_pending = False
        self._pending_reversal = 0
        self._last_close: float | None = None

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
        prior = self._snapshot_line()
        signals = self._advance(bar=bar, trade=True)
        close = bar.close.as_double()
        self._last_close = close
        side = self._current_side()
        # Risk exit runs before indicator readiness and pending-order checks.
        if self._exit_pending or self._stop_triggered(close, side):
            self._latch_exit(side)
            return
        if signals is None or self._has_pending() or prior is None:
            return

        line = signals["line"]
        buy = crossed_over(prior["close"], prior["line"], close, line)
        sell = crossed_under(prior["close"], prior["line"], close, line)
        if buy and side != 1:
            self._reverse_to(1, side, close)
        elif sell and side != -1:
            self._reverse_to(-1, side, close)

    def _stop_triggered(self, close: float, side: int) -> bool:
        """Close-based percent stop; rebuilt from the average fill when unrecorded."""
        if side == 0:
            return False
        if self._stop_side != side:
            average_entry = self._average_entry()
            if average_entry is None:
                return True
            self._set_stop(side, average_entry)
        if side == 1:
            return close <= self._stop_price
        return close >= self._stop_price

    def _set_stop(self, side: int, anchor: float) -> None:
        self._stop_side = side
        if side == 1:
            self._stop_price = anchor * (1.0 - float(self.config.long_stop_loss_pct))
        else:
            self._stop_price = anchor * (1.0 + float(self.config.short_stop_loss_pct))

    def _reverse_to(self, target: int, side: int, price: float) -> None:
        if side != 0:
            # Close-then-open: the replacement is sized only once the account is flat.
            self._pending_reversal = target
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._pending_reversal = 0
        self._submit_entry(target, price)

    def on_position_closed(self, event) -> None:
        target = self._pending_reversal
        if target == 0 or self._exit_pending or self._last_close is None:
            return
        if self._current_side() != 0 or self._has_pending():
            return
        self._pending_reversal = 0
        self._submit_entry(target, self._last_close)

    def _snapshot_line(self) -> dict[str, float] | None:
        if self._prev_close is None or self._prev_line is None:
            return None
        return {"close": self._prev_close, "line": self._prev_line}

    def _advance(self, *, bar: Bar, trade: bool) -> dict[str, float] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_ha_open = self._ha.prev_ha_open
        prev_ha_close = self._ha.prev_ha_close
        self._ha.update(open_, high, low, close)

        reverse_close = close
        if prev_ha_open is not None and prev_ha_close is not None:
            reverse_close = (2.0 * (prev_ha_open + prev_ha_close)) - high - low - open_
            if reverse_close < low:
                reverse_close = (low + reverse_close) / 2.0
            elif reverse_close > high:
                reverse_close = (high + reverse_close) / 2.0

        self._reverse_history.append(reverse_close)
        period = int(self.config.smoothing_period)
        if len(self._reverse_history) < period:
            return None
        line = sum(self._reverse_history) / len(self._reverse_history)

        if not trade:
            return None

        result = {"line": line}
        self._prev_close = close
        self._prev_line = line
        return result

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_entry(self, target: int, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
                quantity=quantity,
                reduce_only=False,
            ),
        )
        # Source anchors the stop on the signal close.
        self._set_stop(target, price)

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return float(positions[0].avg_px_open) if positions else None

    def _latch_exit(self, side: int) -> None:
        """Cancel orders and keep closing until actually flat with nothing pending."""
        self._exit_pending = True
        self._pending_reversal = 0
        self.cancel_all_orders(self.config.instrument_id)
        if side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _quantity(self, price: float):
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
        self._pending_reversal = 0
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ha = _HeikinAshiState()
        self._reverse_history.clear()
        self._prev_close = None
        self._prev_line = None
        self._stop_price = 0.0
        self._stop_side = 0
        self._exit_pending = False
        self._pending_reversal = 0
        self._last_close = None
