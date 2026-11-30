from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "salmon"


class SalmonConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """RSI mean-reversion cross-back strategy ported from Senpi Salmon."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-HOUR-LAST-INTERNAL"
    rsi_period: PositiveInt = 14
    oversold_level: PositiveFloat = 30.0
    overbought_level: PositiveFloat = 70.0
    cross_lookback: PositiveInt = 5
    apex_score: PositiveFloat = 7.0
    good_score: PositiveFloat = 5.0
    min_score: PositiveFloat = 5.0
    good_size_multiplier: PositiveFloat = 2.0
    apex_size_multiplier: PositiveFloat = 3.75
    base_roe_leverage: PositiveFloat = 1.2
    good_roe_leverage: PositiveFloat = 1.2
    apex_roe_leverage: PositiveFloat = 1.5
    stop_loss_roe_pct: PositiveFloat = 8.0
    max_hold_hours: PositiveInt = 12
    weak_peak_min_roe_pct: PositiveFloat = 2.0
    recent_signal_ttl_hours: PositiveInt = 4
    allow_short: bool = True
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.024
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.108


def _calc_rsi(closes: list[float], period: int = 14) -> float:
    if len(closes) < period + 1:
        return 50.0
    gains: list[float] = []
    losses: list[float] = []
    for index in range(1, len(closes)):
        delta = closes[index] - closes[index - 1]
        gains.append(max(0.0, delta))
        losses.append(max(0.0, -delta))
    avg_gain = sum(gains[-period:]) / period
    avg_loss = sum(losses[-period:]) / period
    if avg_loss == 0:
        return 100.0
    return 100.0 - (100.0 / (1.0 + avg_gain / avg_loss))


def _rsi_series(closes: list[float], period: int = 14) -> list[float]:
    return [_calc_rsi(closes[: index + 1], period) for index in range(len(closes))]


def _price_momentum(closes: list[float], n_bars: int = 1) -> float:
    if len(closes) < n_bars + 1 or n_bars < 1:
        return 0.0
    old = closes[-(n_bars + 1)]
    new = closes[-1]
    if old <= 0:
        return 0.0
    return ((new - old) / old) * 100.0


def _reversion_score(depth: float, turn: float, price_move_pct: float) -> tuple[float, list[str]]:
    score = 0.0
    reasons: list[str] = []
    if depth >= 18:
        score += 4.0
        reasons.append(f"depth_{depth:.0f}")
    elif depth >= 12:
        score += 3.0
        reasons.append(f"depth_{depth:.0f}")
    elif depth >= 6:
        score += 2.0
        reasons.append(f"depth_{depth:.0f}")
    else:
        score += 1.0
        reasons.append(f"depth_{depth:.0f}")

    if turn >= 10:
        score += 2.0
        reasons.append(f"turn_{turn:.0f}")
    elif turn >= 4:
        score += 1.0
        reasons.append(f"turn_{turn:.0f}")

    abs_move = abs(price_move_pct)
    if abs_move >= 1.0:
        score += 2.0
        reasons.append(f"px_{price_move_pct:+.2f}%")
    elif abs_move >= 0.3:
        score += 1.0
        reasons.append(f"px_{price_move_pct:+.2f}%")
    return score, reasons


def _detect_reversion_signal(
    closes: list[float],
    *,
    period: int,
    oversold: float,
    overbought: float,
    cross_lookback: int,
) -> dict | None:
    if len(closes) < period + cross_lookback + 1:
        return None

    rsi = _rsi_series(closes, period)
    current = rsi[-1]
    previous = rsi[-2]
    window = rsi[-(cross_lookback + 1) : -1]
    if not window:
        return None

    last_close = closes[-1]
    prior_close = closes[-2]

    min_recent = min(window)
    if (
        min_recent < oversold
        and current >= oversold
        and current > previous
        and last_close > prior_close
    ):
        depth = oversold - min_recent
        turn = current - previous
        price_move = _price_momentum(closes, 1)
        score, comp = _reversion_score(depth, turn, price_move)
        return {
            "direction": "LONG",
            "score": score,
            "rsi": round(current, 1),
            "reasons": [f"rsi_cross_up_{previous:.0f}->{current:.0f}", f"min_rsi_{min_recent:.0f}"] + comp,
        }

    max_recent = max(window)
    if (
        max_recent > overbought
        and current <= overbought
        and current < previous
        and last_close < prior_close
    ):
        depth = max_recent - overbought
        turn = previous - current
        price_move = _price_momentum(closes, 1)
        score, comp = _reversion_score(depth, turn, price_move)
        return {
            "direction": "SHORT",
            "score": score,
            "rsi": round(current, 1),
            "reasons": [f"rsi_cross_down_{previous:.0f}->{current:.0f}", f"max_rsi_{max_recent:.0f}"] + comp,
        }
    return None


def _trailing_lock_pct(peak_roe_pct: float) -> float | None:
    if peak_roe_pct >= 50.0:
        return 85.0
    if peak_roe_pct >= 35.0:
        return 75.0
    if peak_roe_pct >= 20.0:
        return 60.0
    if peak_roe_pct >= 12.0:
        return 40.0
    return None


class Salmon(Strategy):
    """RSI mean-reversion dip-buyer ported from Senpi Salmon.

    Enters when RSI(14) dips below oversold and crosses back up with price
    confirmation (symmetric short on overbought fade). Exits use a simplified
    DSL: stop loss, trailing profit lock, weak-peak time cut, and opposite signal.

    Managed runtime contract: one netting position, no adds, no reversal. Openings go
    only through the shared capital-fraction decision with the Runtime exposure snapshot.
    The source score tiers ``balance x margin_pct x leverage`` (base 2% x 1.2 = 0.024,
    good 4% x 1.2 = 0.048, apex 6% x 1.5 = 0.09 in the default preset) map to
    ``order_fraction`` 0.024 at venue leverage 1 with bounded tier multipliers
    (good 2.0, apex 3.75); ``order_fraction x`` the largest multiplier must fit the
    envelope. The source tier leverages survive only as ROE leverages that scale price
    moves for every exit threshold; ROE is measured from the actual average fill. Every
    exit latches: cancel open orders and keep closing reduce-only until actually flat
    with no working orders. An open position with no known entry state (for example
    after a restart) is closed instead of being held or added to.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, tier multipliers, ROE
    leverage split, actual-fill ROE, restart protection and exit latch.
    """

    def __init__(self, config: SalmonConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        largest = max(1.0, config.good_size_multiplier, config.apex_size_multiplier)
        if config.order_fraction * largest > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x largest tier multiplier exceeds exposure envelope")
        roe_leverages = (config.base_roe_leverage, config.good_roe_leverage, config.apex_roe_leverage)
        if min(roe_leverages) < 1.0:
            raise ValueError("ROE leverages must be >= 1")
        if not 0.1 <= config.stop_loss_roe_pct < 100.0 * min(roe_leverages):
            raise ValueError("stop_loss_roe_pct must be at least 0.1 and below 100 x the smallest ROE leverage")
        self.instrument: Instrument | None = None
        self.signal_bar_type, self.composite_bar_type = self._resolve_bar_type(config.signal_bar_spec)
        history_len = max(config.rsi_period + config.cross_lookback + 2, 40)
        self._closes: deque[float] = deque(maxlen=history_len)
        self._entry_price: float | None = None
        self._entry_side: OrderSide | None = None
        self._entry_leverage: float = 1.0
        self._entry_ns: int | None = None
        self._peak_roe_pct: float = 0.0
        self._last_signal_ns: int | None = None
        self._exit_pending = False

    def _resolve_bar_type(self, bar_spec: str) -> tuple[BarType, BarType | None]:
        requested = BarType.from_str(f"{self.config.instrument_id}-{bar_spec}")
        if self.config.bar_type.spec.timedelta == requested.spec.timedelta:
            return self.config.bar_type, None

        source_spec = str(self.config.bar_type).removeprefix(f"{self.config.instrument_id}-")
        source_prefix, _, source_origin = source_spec.rsplit("-", 2)
        composite = BarType.from_str(f"{requested}@{source_prefix}-{source_origin}")
        return requested, composite

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        if self.composite_bar_type is None:
            self.request_bars(self.signal_bar_type, start=start)
            self.subscribe_bars(self.signal_bar_type)
        else:
            self.request_aggregated_bars([self.composite_bar_type], start=start)
            self.subscribe_bars(self.composite_bar_type)

    def _is_signal_bar(self, bar: Bar) -> bool:
        if bar.bar_type == self.signal_bar_type:
            return True
        return self.composite_bar_type is not None and bar.bar_type == self.composite_bar_type

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and self._is_signal_bar(data):
            self._append_close(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or not self._is_signal_bar(bar):
            return

        self._append_close(bar.close.as_double())
        if len(self._closes) < self.config.rsi_period + self.config.cross_lookback + 1:
            return

        signal = _detect_reversion_signal(
            list(self._closes),
            period=self.config.rsi_period,
            oversold=float(self.config.oversold_level),
            overbought=float(self.config.overbought_level),
            cross_lookback=self.config.cross_lookback,
        )

        if self._exit_pending and self._continue_exit():
            return
        if not self.portfolio.is_flat(self.config.instrument_id):
            self._manage_open_position(bar, signal)
            return

        if self._has_pending():
            return
        if self._recently_signaled(bar.ts_event):
            return
        if signal is None or signal["score"] < self.config.min_score:
            return

        direction = signal["direction"]
        if direction == "SHORT" and not self.config.allow_short:
            return

        size_multiplier, roe_leverage = self._sizing(signal["score"])
        side = OrderSide.BUY if direction == "LONG" else OrderSide.SELL
        price = bar.close.as_double()
        self._enter(side, price, size_multiplier, roe_leverage, bar.ts_event)

    def _append_close(self, close: float) -> None:
        self._closes.append(close)

    def _recently_signaled(self, ts_event: int) -> bool:
        if self._last_signal_ns is None:
            return False
        ttl_ns = int(self.config.recent_signal_ttl_hours) * 3_600 * 1_000_000_000
        return (ts_event - self._last_signal_ns) < ttl_ns

    def _sizing(self, score: float) -> tuple[float, float]:
        """Return (strategy_size_multiplier, roe_leverage) for the source score tier."""
        if score >= self.config.apex_score:
            return float(self.config.apex_size_multiplier), float(self.config.apex_roe_leverage)
        if score >= self.config.good_score:
            return float(self.config.good_size_multiplier), float(self.config.good_roe_leverage)
        return 1.0, float(self.config.base_roe_leverage)

    def _manage_open_position(self, bar: Bar, signal: dict | None) -> bool:
        if self.portfolio.is_flat(self.config.instrument_id):
            self._clear_entry_state()
            return False

        if self._entry_price is None or self._entry_side is None:
            # Open position without known entry state (e.g. restart): exit, never add.
            self._close_position("unknown_entry_state")
            return True

        price = bar.close.as_double()
        roe_pct = self._position_roe_pct(price)
        self._peak_roe_pct = max(self._peak_roe_pct, roe_pct)
        held_hours = (bar.ts_event - (self._entry_ns or bar.ts_event)) / 3_600_000_000_000

        # Rounded to avoid float boundary misses at exactly the stop level.
        if round(roe_pct, 9) <= -float(self.config.stop_loss_roe_pct):
            self._close_position("stop_loss")
            return True

        if held_hours >= float(self.config.max_hold_hours) and roe_pct < float(self.config.weak_peak_min_roe_pct):
            self._close_position("weak_peak")
            return True

        lock_pct = _trailing_lock_pct(self._peak_roe_pct)
        if lock_pct is not None and self._peak_roe_pct > 0.0:
            floor_roe = self._peak_roe_pct * (lock_pct / 100.0)
            if roe_pct <= floor_roe:
                self._close_position("trailing_lock")
                return True

        if signal is not None:
            if self._entry_side == OrderSide.BUY and signal["direction"] == "SHORT":
                self._close_position("opposite_signal")
                return True
            if self._entry_side == OrderSide.SELL and signal["direction"] == "LONG":
                self._close_position("opposite_signal")
                return True

        return True

    def _position_roe_pct(self, price: float) -> float:
        entry = self._average_entry_price()
        side = self._entry_side
        leverage = self._entry_leverage
        if entry is None or entry <= 0 or side is None:
            return 0.0
        move_pct = (price - entry) / entry * 100.0
        if side == OrderSide.SELL:
            move_pct = -move_pct
        return move_pct * leverage

    def _average_entry_price(self) -> float | None:
        """Actual average fill of the open position; the signal close only as fallback."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if positions:
            return float(positions[0].avg_px_open)
        return self._entry_price

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _continue_exit(self) -> bool:
        """Keep closing until actually flat with nothing pending; True while in progress."""
        self.cancel_all_orders(self.config.instrument_id)
        if not self.portfolio.is_flat(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _close_position(self, reason: str) -> None:
        self.log.info(f"Closing Salmon position: {reason}")
        self._exit_pending = True
        self._clear_entry_state()
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _clear_entry_state(self) -> None:
        self._entry_price = None
        self._entry_side = None
        self._entry_leverage = 1.0
        self._entry_ns = None
        self._peak_roe_pct = 0.0

    def _enter(
        self,
        side: OrderSide,
        price: float,
        size_multiplier: float,
        roe_leverage: float,
        ts_event: int,
    ) -> bool:
        assert self.instrument is not None
        quantity = self._position_quantity(price, strategy_size_multiplier=size_multiplier)
        if quantity is None:
            return False
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)
        self._entry_price = price
        self._entry_side = side
        self._entry_leverage = roe_leverage
        self._entry_ns = ts_event
        self._peak_roe_pct = 0.0
        self._last_signal_ns = ts_event
        return True

    def _position_quantity(self, price: float, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                strategy_size_multiplier=strategy_size_multiplier,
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
                     "strategy_size_multiplier": strategy_size_multiplier,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        if self.composite_bar_type is not None:
            self.unsubscribe_bars(self.composite_bar_type)
        else:
            self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._closes.clear()
        self._clear_entry_state()
        self._last_signal_ns = None
