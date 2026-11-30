from __future__ import annotations

from collections import deque
from datetime import timedelta
import math

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-crossover-bollinger-double-entry"
MAX_LEGS = 2


class EmaCrossoverBollingerDoubleEntryStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configure the daily long-only EMA and Bollinger breakout strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    atr_period: PositiveInt = 14
    atr_multiplier: PositiveFloat = 1.0
    use_atr_stop_loss: bool = True
    stop_loss_days: PositiveInt = 5
    risk_per_trade: PositiveFloat = 3.0
    bb_risk_per_trade: PositiveFloat = 1.5
    bb_length: PositiveInt = 55
    bb_multiplier: PositiveFloat = 0.9
    use_bb_pause_resume: bool = False
    warmup_days: PositiveInt = 60
    max_size_multiplier: PositiveFloat = 1.0
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.5
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class EmaCrossoverBollingerDoubleEntryStrategy(Strategy):
    """Enter long on an EMA cross or upper-band breakout and share one fixed stop.

    Every opening leg goes through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The source risk sizing (risk percent / stop distance of
    account equity) becomes a strategy_size_multiplier bounded by max_size_multiplier on
    the order_fraction budget. At most MAX_LEGS legs (primary plus one Bollinger add-on)
    are open per exposure cycle; a same-bar add-on counts the primary's submitted notional
    as reserved exposure, and order_fraction x max_size_multiplier x MAX_LEGS must fit the
    envelope. Stop, cross and pause exits cancel open orders and latch a reduce-only close
    of the actual position until flat with nothing pending. A position found without a
    recorded stop (e.g. after a restart; the ATR or rolling-low distance cannot be
    reconstructed) or without a strategy position record is closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing with bounded risk
    multiplier, two-leg cap, restart protection and exit latch.
    """

    def __init__(self, config: EmaCrossoverBollingerDoubleEntryStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction * config.max_size_multiplier * MAX_LEGS > (
            config.max_total_exposure_fraction + 1e-12
        ):
            raise ValueError("order_fraction x max_size_multiplier x legs exceeds exposure envelope")
        if config.atr_multiplier < 0.01:
            raise ValueError("atr_multiplier must be at least 0.01")
        for name in ("risk_per_trade", "bb_risk_per_trade"):
            if not 0.0 < float(getattr(config, name)) < 100.0:
                raise ValueError(f"{name} must be above 0 and below 100")
        self.instrument: Instrument | None = None
        self._closes: deque[float] = deque(maxlen=config.bb_length)
        self._lows: deque[float] = deque(maxlen=config.stop_loss_days)
        self._true_ranges: deque[float] = deque(maxlen=config.atr_period)
        self._fast_seed: deque[float] = deque(maxlen=config.fast_length)
        self._slow_seed: deque[float] = deque(maxlen=config.slow_length)
        self._fast_ema: float | None = None
        self._slow_ema: float | None = None
        self._atr: float | None = None
        self._previous_close: float | None = None
        self._previous_upper: float | None = None
        self._in_position = False
        self._pause_trading = False
        self._stop_loss: float | None = None
        self._legs = 0
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_values(
                high=data.high.as_double(),
                low=data.low.as_double(),
                close=data.close.as_double(),
            )

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        previous_fast = self._fast_ema
        previous_slow = self._slow_ema
        previous_close = self._previous_close
        previous_upper = self._previous_upper
        basis, upper = self._update_values(high=high, low=low, close=close)

        in_position = self._has_position()
        if not in_position and not self._has_pending():
            self._legs = 0
        if in_position and not self._exit_pending and (
            self._stop_loss is None or not self._strategy_position_recorded()
        ):
            # Unknown stop (restart) or unrecorded position: exit rather than hold unprotected.
            self._in_position = False
            self._stop_loss = None
            self._exit_pending = True
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            in_position = False
            self._legs = 0

        if not self._ready(basis, upper, previous_fast, previous_slow):
            return

        assert self._fast_ema is not None
        assert self._slow_ema is not None
        assert self._atr is not None
        assert basis is not None
        assert upper is not None
        long_cross = previous_fast <= previous_slow and self._fast_ema > self._slow_ema
        short_cross = previous_fast >= previous_slow and self._fast_ema < self._slow_ema
        bullish = self._fast_ema > self._slow_ema
        bb_breakout = (
            previous_close is not None
            and previous_upper is not None
            and close > upper
            and previous_close <= previous_upper
        )

        prior_legs: list[tuple[str, float]] = []
        entry_allowed = not self.config.use_bb_pause_resume or close > basis
        entry_signal = (long_cross or (bb_breakout and bullish)) and entry_allowed and not self._pause_trading
        if entry_signal and not self._in_position and self._legs < MAX_LEGS:
            stop_loss = self._calculate_stop_loss(
                close=close,
                atr=self._atr,
                lowest_low=min(self._lows),
                use_atr=self.config.use_atr_stop_loss,
                atr_multiplier=self.config.atr_multiplier,
            )
            if self._submit_risk_entry(self.config.risk_per_trade, close, stop_loss, prior_legs):
                self._stop_loss = stop_loss
                self._in_position = True
                self._pause_trading = False

        # Pine evaluates this block after the primary entry, so a flat-band breakout
        # submits both the primary order and the additional breakout order.
        if (
            self._in_position
            and bb_breakout
            and bullish
            and entry_allowed
            and self._stop_loss is not None
            and self._legs < MAX_LEGS
        ):
            self._submit_risk_entry(self.config.bb_risk_per_trade, close, self._stop_loss, prior_legs)

        exposed = bool(prior_legs) or self._has_position()
        if short_cross:
            self._close_exposure(exposed)
            self._in_position = False
            self._pause_trading = False
            self._stop_loss = None
        elif self.config.use_bb_pause_resume and self._in_position and close < basis:
            self._close_exposure(exposed)
            self._in_position = False
            self._pause_trading = True
            self._stop_loss = None

        if self.config.use_bb_pause_resume and self._pause_trading and close > basis:
            self._pause_trading = False

        if exposed and not self._exit_pending and self._stop_loss is not None and low <= self._stop_loss:
            self._close_exposure(exposed)
            # The FMZ source deliberately leaves its logical in-position flag set
            # after a stop fill, while retaining the shared stop for later add-ons.

    def _update_values(self, *, high: float, low: float, close: float) -> tuple[float | None, float | None]:
        """Update Pine-compatible seeded EMA, Wilder ATR, bands, and rolling lows."""
        previous_close = self._previous_close
        true_range = high - low
        if previous_close is not None:
            true_range = max(true_range, abs(high - previous_close), abs(low - previous_close))

        self._fast_ema = self._next_ema(close, self.config.fast_length, self._fast_seed, self._fast_ema)
        self._slow_ema = self._next_ema(close, self.config.slow_length, self._slow_seed, self._slow_ema)
        self._atr = self._next_rma(true_range, self.config.atr_period, self._true_ranges, self._atr)
        self._closes.append(close)
        self._lows.append(low)
        basis, upper = self._bands(tuple(self._closes), self.config.bb_length, self.config.bb_multiplier)
        self._previous_close = close
        self._previous_upper = upper
        return basis, upper

    @staticmethod
    def _next_ema(value: float, length: int, seed: deque[float], current: float | None) -> float | None:
        """Return an EMA seeded with the source SMA after exactly length samples."""
        if current is None:
            seed.append(value)
            if len(seed) < length:
                return None
            return sum(seed) / length
        alpha = 2.0 / (length + 1.0)
        return alpha * value + (1.0 - alpha) * current

    @staticmethod
    def _next_rma(value: float, length: int, seed: deque[float], current: float | None) -> float | None:
        """Return Pine's Wilder moving average seeded by a simple average."""
        if current is None:
            seed.append(value)
            if len(seed) < length:
                return None
            return sum(seed) / length
        return (current * (length - 1) + value) / length

    @staticmethod
    def _bands(values: tuple[float, ...], length: int, multiplier: float) -> tuple[float | None, float | None]:
        """Return the close-only population-variance basis and upper band."""
        if len(values) < length:
            return None, None
        basis = sum(values) / length
        deviation = math.sqrt(sum((value - basis) ** 2 for value in values) / length)
        return basis, basis + multiplier * deviation

    @staticmethod
    def _calculate_stop_loss(
        *,
        close: float,
        atr: float,
        lowest_low: float,
        use_atr: bool,
        atr_multiplier: float,
    ) -> float:
        """Return the fixed ATR or rolling-low stop selected at primary entry."""
        return close - atr * atr_multiplier if use_atr else lowest_low

    @staticmethod
    def _position_size(equity: float, risk_percent: float, close: float, stop_loss: float) -> float:
        """Return risk capital divided by the positive distance to the shared stop."""
        distance = close - stop_loss
        if distance <= 0.0:
            raise ValueError("Stop loss must be below the entry close")
        return equity * (risk_percent / 100.0) / distance

    def _ready(
        self,
        basis: float | None,
        upper: float | None,
        previous_fast: float | None,
        previous_slow: float | None,
    ) -> bool:
        return (
            basis is not None
            and upper is not None
            and previous_fast is not None
            and previous_slow is not None
            and self._fast_ema is not None
            and self._slow_ema is not None
            and self._atr is not None
            and len(self._lows) == self.config.stop_loss_days
        )

    def _risk_multiplier(self, risk_percent: float, close: float, stop_loss: float) -> float | None:
        """Return the source risk fraction of capital, bounded by max_size_multiplier."""
        distance = close - stop_loss
        if close <= 0.0 or distance <= 0.0:
            return None
        return min(
            (float(risk_percent) / 100.0) / (distance / close),
            float(self.config.max_size_multiplier),
        )

    def _submit_risk_entry(
        self,
        risk_percent: float,
        close: float,
        stop_loss: float,
        prior_legs: list[tuple[str, float]],
    ) -> bool:
        """Size one opening leg through the managed decision and submit a market buy."""
        assert self.instrument is not None
        multiplier = self._risk_multiplier(risk_percent, close, stop_loss)
        if multiplier is None or multiplier <= 0.0:
            self.log.warning("Entry skipped: stop loss is not below the entry close")
            return False
        quantity = self._qty(close, multiplier, tuple(prior_legs))
        if quantity is None:
            return False
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)
        self._legs += 1
        prior_legs.append(
            (str(order.client_order_id), float(quantity) * close * float(self.instrument.multiplier)),
        )
        return True

    def _qty(
        self,
        price: float,
        size_multiplier: float = 1.0,
        prior_legs: tuple[tuple[str, float], ...] = (),
    ):
        """Size one opening leg from the Runtime snapshot plus this bar's earlier legs.

        Earlier legs are excluded from the snapshot and added back explicitly at their
        submitted notional so a leg is counted exactly once whether or not the Runtime
        has already reserved it.
        """
        try:
            excluded = {"exclude_order_ids": tuple(key for key, _ in prior_legs)} if prior_legs else {}
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
                **excluded,
            )
            reserved = snapshot.reserved_open_order_exposure + sum(n for _, n in prior_legs)
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                strategy_size_multiplier=size_multiplier,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=reserved,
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
                     "strategy_size_multiplier": size_multiplier,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": reserved,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _close_exposure(self, exposed: bool) -> None:
        """Latch a reduce-only close of the actual position when exposure exists."""
        if exposed:
            self._latch_exit(self._has_position())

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

    def _has_position(self) -> bool:
        return self.portfolio.is_net_long(self.config.instrument_id) or self.portfolio.is_net_short(
            self.config.instrument_id,
        )

    def _strategy_position_recorded(self) -> bool:
        return bool(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._lows.clear()
        self._true_ranges.clear()
        self._fast_seed.clear()
        self._slow_seed.clear()
        self._fast_ema = None
        self._slow_ema = None
        self._atr = None
        self._previous_close = None
        self._previous_upper = None
        self._in_position = False
        self._pause_trading = False
        self._stop_loss = None
        self._legs = 0
        self._exit_pending = False
