from __future__ import annotations

from collections import deque
from datetime import timedelta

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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "donchian-ema-pullback-bracket-flip"


class DonchianEmaPullbackBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    donchian_length: PositiveInt = 20
    ema_length: PositiveInt = 200
    risk_reward_ratio: PositiveFloat = 1.5
    long_pullback_mult: PositiveFloat = 0.995
    short_pullback_mult: PositiveFloat = 1.005
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DonchianEmaPullbackBracketFlip(Strategy):
    """Donchian pullback breakout with EMA filter and R:R bracket exits.

    FMZ index 5511 (追踪型突破策略Tracking-Breakout-Strategy.md). Executable Pine:
    after a lower-band touch, enter long when price breaks upper Donchian band above
    EMA; mirror short after upper-band touch; bracket stop at channel band with
    pullback multiplier and take-profit from risk-reward ratio. Resets breakout
    memory while in a position. Source ``period: 4h`` → ``4-HOUR-LAST-EXTERNAL``.

    Changelog: 2026-08-21 — in-position ``_advance`` returns explicit
    ``long_sig=False`` / ``short_sig=False`` so same-bar bracket exits cannot
    KeyError in ``on_bar``.

    The bracket is strategy-side (completed-bar stop/take-profit checks closed at
    market), not venue orders. Managed runtime contract: one netting position,
    entered only when flat with no pending orders and sized by the shared
    capital-fraction decision against the Runtime exposure snapshot
    (``notional_fraction`` of account balance is replaced by ``order_fraction``
    of ``initial_capital x leverage``). A bracket breach, or a position without a
    known bracket, cancels open orders and closes reduce-only through a latch
    that repeats until actually flat with no pending orders; no entry is taken
    on that path.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, unknown-bracket
    exit and exit latch.
    """

    def __init__(self, config: DonchianEmaPullbackBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        lb = int(config.donchian_length)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._highs: deque[float] = deque(maxlen=lb)
        self._lows: deque[float] = deque(maxlen=lb)
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._previous_is_high = False
        self._previous_is_low = False
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        bracket_hit = (is_long or is_short) and self._bracket_hit(high, low, is_long=is_long)
        if bracket_hit:
            self._stop_price = self._take_profit_price = 0.0

        state = self._advance(bar, trade=True)
        if self._exit_pending or bracket_hit:
            if self._latch_exit():
                return
            is_long = is_short = False
        if state is None or self._has_pending():
            return

        if is_long or is_short:
            return

        close = state["close"]
        if state["long_sig"]:
            stop = state["lower"] * float(self.config.long_pullback_mult)
            risk_frac = 1.0 - stop / close
            self._stop_price = stop
            self._take_profit_price = close * (risk_frac * float(self.config.risk_reward_ratio) + 1.0)
            self._enter(OrderSide.BUY, close)
        elif state["short_sig"]:
            stop = state["upper"] * float(self.config.short_pullback_mult)
            risk_frac = 1.0 - close / stop
            self._stop_price = stop
            self._take_profit_price = close - risk_frac * float(self.config.risk_reward_ratio) * close
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._ema.update_raw(close)

        lb = int(self.config.donchian_length)
        if len(self._highs) < lb or not self._ema.initialized:
            return None

        upper = max(self._highs)
        lower = min(self._lows)
        ema_val = self._ema.value
        assert ema_val is not None

        if high >= upper:
            self._previous_is_high = True
        if low <= lower:
            self._previous_is_low = True

        if trade:
            trade_id = self.config.instrument_id
            if self.portfolio.is_net_long(trade_id) or self.portfolio.is_net_short(trade_id):
                self._previous_is_high = False
                self._previous_is_low = False
                return {
                    "long_sig": False,
                    "short_sig": False,
                    "close": close,
                    "lower": lower,
                    "upper": upper,
                }

        long_cond = high >= upper and close > ema_val
        short_cond = low <= lower and close < ema_val
        if not trade:
            return None
        long_sig = self._previous_is_low and long_cond
        short_sig = self._previous_is_high and short_cond
        return {
            "long_sig": long_sig,
            "short_sig": short_sig,
            "close": close,
            "lower": lower,
            "upper": upper,
        }

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        if self._stop_price <= 0.0 and self._take_profit_price <= 0.0:
            # No known bracket (restart or external position): exit rather than hold unprotected.
            return True
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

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
        """Size an opening from the Runtime snapshot; never assume zero exposure."""
        instrument = self.instrument
        assert instrument is not None
        config = self.config
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [config.instrument_id], fallback_price=price,
            )
            decision = capital_fraction_decision(
                initial_capital=config.initial_capital,
                leverage=config.leverage,
                order_fraction=config.order_fraction,
                max_total_exposure_fraction=config.max_total_exposure_fraction,
                max_equivalent_leverage=config.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(instrument.multiplier),
                min_quantity=(
                    float(instrument.min_quantity) if instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(instrument.min_notional) if instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(config.instrument_id),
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._highs.clear()
        self._lows.clear()
        self._ema.reset()
        self._previous_is_high = False
        self._previous_is_low = False
        self._stop_price = 0.0
        self._take_profit_price = 0.0
