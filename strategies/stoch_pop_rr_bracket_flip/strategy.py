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


STRATEGY_SLUG = "stoch-pop-rr-bracket-flip"


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class StochPopRrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stoch_length: PositiveInt = 14
    smooth_k: PositiveInt = 5
    upper_line: PositiveFloat = 93.0
    mid_line: PositiveFloat = 40.0
    lower_line: PositiveFloat = 15.0
    stop_loss_pct: PositiveFloat = 1.0
    risk_reward_ratio: PositiveFloat = 1.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class StochPopRrBracketFlip(Strategy):
    """Stochastic level crosses with percent stop and risk-reward brackets.

    FMZ index 3753 (Multi-Parameter-Stochastic-Intelligent-Trend-Trading-Strategy.md).
    Long on K crossing above 15 or 40; short on K crossing below 93 or 40. Brackets
    use Pine default 1% stop and 1:1 risk-reward. EMA overlays are display-only.
    Source ``period: 4h`` → ``4-HOUR-LAST-EXTERNAL``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    The source ``use_stop_loss`` toggle is removed: the ``stop_loss_pct`` bracket stop is
    always active. Bracket hits cancel open orders and latch reduce-only closes until
    flat with nothing pending (no entry on that bar). After a restart the brackets are
    rebuilt from the actual average entry (``avg_px_open``); a position without a
    strategy record is closed. A flip closes first and opens the new side only after
    ``on_position_closed`` proves the account flat with nothing pending.
    """

    def __init__(self, config: StochPopRrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.lower_line >= config.mid_line or config.mid_line >= config.upper_line:
            raise ValueError("stochastic levels must satisfy lower < mid < upper")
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
        hist = int(config.stoch_length) + int(config.smooth_k) + 10
        self._highs: deque[float] = deque(maxlen=hist)
        self._lows: deque[float] = deque(maxlen=hist)
        self._closes: deque[float] = deque(maxlen=hist)
        self._k_raw: deque[float] = deque(maxlen=hist)
        self._prev_k: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signals = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        risk_exit = False
        if in_position and not self._exit_pending:
            entry = self._fill_price()
            if entry is None:
                # Net position without a strategy position record: exit, never hold unprotected.
                risk_exit = True
            else:
                if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
                    # Restart without bracket state: rebuild from the actual average entry.
                    self._set_brackets(entry, long=is_long)
                if is_long:
                    risk_exit = low <= self._stop_price or high >= self._take_profit_price
                else:
                    risk_exit = high >= self._stop_price or low <= self._take_profit_price
        if self._exit_pending or risk_exit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
            self._stop_price = self._take_profit_price = 0.0
        if signals is None or self._has_pending():
            return
        long_sig, short_sig, _k = signals
        if long_sig and not is_long:
            self._stage(OrderSide.BUY, close)
        elif short_sig and not is_short:
            self._stage(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, float] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        raw = self._raw_stoch()
        if raw is not None:
            self._k_raw.append(raw)
        k = self._smooth_k()
        if k is None or self._prev_k is None:
            if k is not None:
                self._prev_k = k
            return None
        lower = float(self.config.lower_line)
        mid = float(self.config.mid_line)
        upper = float(self.config.upper_line)
        long_sig = crossed_over(self._prev_k, lower, k, lower) or crossed_over(
            self._prev_k, mid, k, mid
        )
        short_sig = crossed_under(self._prev_k, upper, k, upper) or crossed_under(
            self._prev_k, mid, k, mid
        )
        self._prev_k = k
        return long_sig, short_sig, k

    def _raw_stoch(self) -> float | None:
        period = int(self.config.stoch_length)
        if len(self._closes) < period:
            return None
        hi = max(list(self._highs)[-period:])
        lo = min(list(self._lows)[-period:])
        close = self._closes[-1]
        return 50.0 if hi <= lo else 100.0 * (close - lo) / (hi - lo)

    def _smooth_k(self) -> float | None:
        if len(self._k_raw) < int(self.config.smooth_k):
            return None
        recent = list(self._k_raw)[-int(self.config.smooth_k) :]
        return sum(recent) / len(recent)

    def _set_brackets(self, price: float, *, long: bool) -> None:
        sl = float(self.config.stop_loss_pct) / 100.0
        rr = float(self.config.risk_reward_ratio)
        if long:
            self._stop_price = price * (1.0 - sl)
            self._take_profit_price = price * (1.0 + sl * rr)
        else:
            self._stop_price = price * (1.0 + sl)
            self._take_profit_price = price * (1.0 - sl * rr)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        qty = self._qty(price)
        if qty is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )
        # Source brackets are anchored at the signal-bar close.
        self._set_brackets(price, long=side == OrderSide.BUY)
        return True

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

    def _stage(self, side: OrderSide, *args) -> None:
        """Open only when flat with nothing pending; otherwise close first and defer."""
        if self._is_flat() and not self._has_pending():
            self._enter(side, *args)
            return
        self._deferred_entry = (side, *args)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._k_raw.clear()
        self._prev_k = None
        self._stop_price = self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
