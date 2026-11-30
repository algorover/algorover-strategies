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


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


STRATEGY_SLUG = "sr-psychology-range-bracket-flip"


class SrPsychologyRangeBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    support_lookback: PositiveInt = 20
    resistance_lookback: PositiveInt = 20
    psych_lookback: PositiveInt = 50
    bull_psych_pct: PositiveFloat = 70.0
    bear_psych_pct: PositiveFloat = 30.0
    use_feedback: bool = True
    reward_risk_ratio: PositiveFloat = 3.0
    risk_per_trade_pct: PositiveFloat = 1.0
    warmup_days: PositiveInt = 60
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SrPsychologyRangeBracketFlip(Strategy):
    """Support/resistance psychology filter with range brackets and flip entries.

    FMZ index 3415 (The-Support-Resistance-Psychology-Candlestick-Feedback-Money-Management-strategy.md).
    Pine compares ``close`` to literal support/resistance and bull/bear psych levels (B-class
    placeholders); this port uses rolling lows/highs and close percentiles instead. Brackets
    use bar-range TP and range-scaled SL (Pine ``loss=supportLvl`` absolute levels converted).
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Strategy Refactor V3: the opening order (only when flat) goes through the shared
    managed capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). The range bracket is re-anchored to every bar
    close, so it is not a loss exit; ``stop_loss_pct`` closes when a completed bar breaches
    that distance from the actual average entry (also after a restart), and a net position
    without a strategy position record is closed. That risk exit latches (cancel orders,
    reduce-only close) until flat with nothing pending; no entry on that path.
    """

    def __init__(self, config: SrPsychologyRangeBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        max_lb = max(int(config.support_lookback), int(config.resistance_lookback), int(config.psych_lookback))
        self._lows: deque[float] = deque(maxlen=max_lb)
        self._highs: deque[float] = deque(maxlen=max_lb)
        self._closes: deque[float] = deque(maxlen=max_lb)
        self._take_profit_price: float | None = None
        self._stop_price: float | None = None
        self._exit_pending = False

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
            self._append(bar := data)
            self._maybe_refresh_brackets(bar, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._append(bar)
        if len(self._closes) < max(
            int(self.config.support_lookback),
            int(self.config.resistance_lookback),
            int(self.config.psych_lookback),
        ):
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            self._take_profit_price = None
            self._stop_price = None
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return

        close = bar.close.as_double()

        if is_long or is_short:
            if self._bracket_hit(close, is_long):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._take_profit_price = None
                self._stop_price = None
                return
            self._maybe_refresh_brackets(bar, trade=False)
            return

        long_cond, short_cond = self._signals(close)
        if long_cond and self.config.use_feedback:
            self._open(OrderSide.BUY, bar)
        elif short_cond and self.config.use_feedback:
            self._open(OrderSide.SELL, bar)

    def _append(self, bar: Bar) -> None:
        self._lows.append(bar.low.as_double())
        self._highs.append(bar.high.as_double())
        self._closes.append(bar.close.as_double())

    def _signals(self, close: float) -> tuple[bool, bool]:
        lows = list(self._lows)
        highs = list(self._highs)
        closes = list(self._closes)
        support = min(lows[-int(self.config.support_lookback) :])
        resistance = max(highs[-int(self.config.resistance_lookback) :])
        psych_window = closes[-int(self.config.psych_lookback) :]
        bull_level = _percentile(psych_window, float(self.config.bull_psych_pct))
        bear_level = _percentile(psych_window, float(self.config.bear_psych_pct))
        long_cond = close > support and close > bull_level
        short_cond = close < resistance and close < bear_level
        return long_cond, short_cond

    def _maybe_refresh_brackets(self, bar: Bar, *, trade: bool) -> None:
        if not self.portfolio.is_flat(self.config.instrument_id):
            high = bar.high.as_double()
            low = bar.low.as_double()
            close = bar.close.as_double()
            bar_range = high - low
            rr = float(self.config.reward_risk_ratio)
            risk = float(self.config.risk_per_trade_pct) / 100.0
            if self.portfolio.is_net_long(self.config.instrument_id):
                self._take_profit_price = close + bar_range * rr
                self._stop_price = close - bar_range * risk
            elif self.portfolio.is_net_short(self.config.instrument_id):
                self._take_profit_price = close - bar_range * rr
                self._stop_price = close + bar_range * risk

    def _bracket_hit(self, close: float, is_long: bool) -> bool:
        if self._take_profit_price is None or self._stop_price is None:
            return False
        if is_long:
            return close >= self._take_profit_price or close <= self._stop_price
        return close <= self._take_profit_price or close >= self._stop_price

    def _open(self, side: OrderSide, bar: Bar) -> None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        bar_range = high - low
        rr = float(self.config.reward_risk_ratio)
        risk = float(self.config.risk_per_trade_pct) / 100.0
        if side == OrderSide.BUY:
            self._take_profit_price = close + bar_range * rr
            self._stop_price = close - bar_range * risk
        else:
            self._take_profit_price = close - bar_range * rr
            self._stop_price = close + bar_range * risk
        quantity = self._qty(close)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._lows.clear()
        self._highs.clear()
        self._closes.clear()
        self._take_profit_price = None
        self._stop_price = None
        self._exit_pending = False
