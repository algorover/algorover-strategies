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
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "momentum-indicator-trend-following"
RISK_PCT_MIN = 0.1


class MomentumIndicatorTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    trading_mode: str = "Unitrend"
    risk_pct: PositiveFloat = 1.0
    take_profit_factor: PositiveFloat = 2.0
    rsi_length: PositiveInt = 50
    rsi_momentum_length: PositiveInt = 24
    price_trend_length: PositiveInt = 50
    rsi_threshold: PositiveFloat = 45.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 50000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class MomentumIndicatorTrendFollowing(Strategy):
    """Long-only daily trend strategy ported from FMZ strategy 435124.

    A long entry requires at least two of three conditions: RSI above 45,
    EMA(RSI) above SMA(RSI), and EMA(close) above SMA(close). The Always Buy
    mode bypasses the score. Open positions retain a fixed stop and profit
    target derived from the average entry price; score deterioration does not
    close a position.

    Strategy Refactor V3: the legacy ``fixed_capital`` x ``leverage`` budget (and the
    balance-reading ``compounding_mode``) is replaced by the shared managed
    capital-fraction decision with the Runtime exposure snapshot (fixed_capital
    50000 = starting balance maps to ``order_fraction`` 1.0 at leverage 1). The
    stop and target are anchored on the actual average fill (``avg_px_open``); a
    stop, target or a position without a strategy position record (for example
    after a restart) cancels open orders and latches reduce-only closes until the
    account is flat with nothing pending.
    """

    def __init__(self, config: MomentumIndicatorTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.trading_mode not in {"Unitrend", "Always Buy"}:
            raise ValueError("trading_mode must be Unitrend or Always Buy")
        if not RISK_PCT_MIN <= float(config.risk_pct) < 100.0:
            raise ValueError("risk_pct must be at least 0.1 and below 100")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction must not exceed max_total_exposure_fraction")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = RelativeStrengthIndex(
            int(config.rsi_length),
            ma_type=MovingAverageType.WILDER,
        )
        self._rsi_values: deque[float] = deque(maxlen=int(config.rsi_momentum_length))
        self._close_values: deque[float] = deque(maxlen=int(config.price_trend_length))
        self._rsi_ema: float | None = None
        self._price_ema: float | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance_signal(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        in_position = is_long or self.portfolio.is_net_short(instrument_id)
        exit_hit = in_position and self._exit_hit(bar, is_long=is_long)
        should_buy = self._advance_signal(close)
        if self._exit_pending or exit_hit:
            if self._latch_exit():
                return
            in_position = False
        if in_position or not should_buy or self._has_pending():
            return

        quantity = self._qty(close)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _exit_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Stop or target from the actual average fill; unknown positions are exited."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or not is_long:
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return self._exit_reason(
            entry_price=entry,
            bar_high=bar.high.as_double(),
            bar_low=bar.low.as_double(),
            risk_pct=float(self.config.risk_pct),
            take_profit_factor=float(self.config.take_profit_factor),
        ) is not None

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry runs on this path.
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

    def _advance_signal(self, close: float) -> bool:
        """Advance all indicators and return the current long-entry signal."""
        price_length = int(self.config.price_trend_length)
        momentum_length = int(self.config.rsi_momentum_length)
        self._close_values.append(close)
        self._price_ema = self._ema_from_window(
            self._price_ema,
            self._close_values,
            price_length,
        )
        self._rsi.update_raw(close)

        if not self._rsi.initialized:
            return False
        rsi_value = float(self._rsi.value)
        self._rsi_values.append(rsi_value)
        self._rsi_ema = self._ema_from_window(
            self._rsi_ema,
            self._rsi_values,
            momentum_length,
        )

        if len(self._close_values) < price_length or len(self._rsi_values) < momentum_length:
            return False
        rsi_sma = sum(self._rsi_values) / momentum_length
        price_sma = sum(self._close_values) / price_length
        score = self._signal_score(
            rsi_value=rsi_value,
            rsi_ema=float(self._rsi_ema),
            rsi_sma=rsi_sma,
            price_ema=float(self._price_ema),
            price_sma=price_sma,
            rsi_threshold=float(self.config.rsi_threshold),
        )
        return self.config.trading_mode == "Always Buy" or score > 1

    @staticmethod
    def _ema_from_window(
        previous: float | None,
        values: deque[float],
        length: int,
    ) -> float | None:
        """Return a Pine-compatible EMA seeded by the first complete SMA window."""
        if len(values) < length:
            return None
        if previous is None:
            return sum(values) / length
        alpha = 2.0 / (length + 1.0)
        return previous + alpha * (values[-1] - previous)

    @staticmethod
    def _signal_score(
        *,
        rsi_value: float,
        rsi_ema: float,
        rsi_sma: float,
        price_ema: float,
        price_sma: float,
        rsi_threshold: float,
    ) -> int:
        """Return the number of satisfied FMZ entry conditions, from zero to three."""
        return sum(
            (
                rsi_ema > rsi_sma,
                rsi_value > rsi_threshold,
                price_ema > price_sma,
            ),
        )

    @staticmethod
    def _exit_reason(
        *,
        entry_price: float,
        bar_high: float,
        bar_low: float,
        risk_pct: float,
        take_profit_factor: float,
    ) -> str | None:
        """Return stop or target for a bar, choosing stop if both levels trade.

        Levels are compared scaled by 100 to avoid float boundary misses.
        """
        if bar_low * 100.0 <= entry_price * (100.0 - risk_pct):
            return "stop"
        if bar_high * 100.0 >= entry_price * (100.0 + risk_pct * take_profit_factor):
            return "target"
        return None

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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._rsi.reset()
        self._rsi_values.clear()
        self._close_values.clear()
        self._rsi_ema = None
        self._price_ema = None
        self._exit_pending = False
