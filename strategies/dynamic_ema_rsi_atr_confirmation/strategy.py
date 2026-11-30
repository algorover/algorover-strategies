from __future__ import annotations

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
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "dynamic-ema-rsi-atr-confirmation"


def crossover_signal(
    previous_fast: float,
    previous_slow: float,
    fast: float,
    slow: float,
    rsi: float,
    overbought: float,
    oversold: float,
) -> int:
    """Return 1 for a confirmed bullish cross, -1 for bearish, otherwise 0."""
    if previous_fast <= previous_slow and fast > slow and rsi < overbought:
        return 1
    if previous_fast >= previous_slow and fast < slow and rsi > oversold:
        return -1
    return 0


def risk_sized_quantity(
    equity: float,
    risk_percent: float,
    atr: float,
    stop_atr_multiple: float,
    contract_multiplier: float = 1.0,
) -> float | None:
    """Return the risk-budget unit quantity, or None for invalid risk inputs."""
    risk_distance = atr * stop_atr_multiple * contract_multiplier
    if equity <= 0.0 or risk_percent <= 0.0 or risk_distance <= 0.0:
        return None
    return equity * (risk_percent / 100.0) / risk_distance


class DynamicEmaRsiAtrConfirmationConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 9
    ema_slow_length: PositiveInt = 21
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    atr_length: PositiveInt = 14
    risk_percent: PositiveFloat = 1.0
    stop_atr_multiple: PositiveFloat = 1.5
    take_profit_atr_multiple: PositiveFloat = 3.0
    max_size_multiplier: PositiveFloat = 2.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.4
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DynamicEmaRsiAtrConfirmation(Strategy):
    """Trade EMA crosses confirmed by RSI with fixed ATR brackets and risk sizing.

    The implementation preserves FMZ strategy 483130: EMA 9/21 crossover direction,
    strict RSI gates, risk budget divided by the 1.5 ATR stop distance, and bracket
    levels frozen from the signal bar close.

    Managed runtime contract: one netting position. The ATR risk size becomes a
    dimensionless ``strategy_size_multiplier`` on ``order_fraction``, clamped to
    ``max_size_multiplier`` (``order_fraction * max_size_multiplier`` must fit
    the exposure envelope), and every opening goes through the shared
    capital-fraction decision against the Runtime exposure snapshot. Same-side
    signals do not add. An opposite signal closes reduce-only first and opens
    only once the strategy is flat with no working orders. The source ATR stop
    and take-profit cancel orders and latch reduce-only closes until flat. After a
    restart a missing bracket is rebuilt from the position's ``avg_px_open`` with the
    current ATR; without a strategy record, average price or ATR it is latch-closed.
    """

    def __init__(self, config: DynamicEmaRsiAtrConfirmationConfig) -> None:
        super().__init__(config)
        if config.ema_fast_length >= config.ema_slow_length:
            raise ValueError("ema_fast_length must be less than ema_slow_length")
        if config.rsi_oversold >= config.rsi_overbought:
            raise ValueError("rsi_oversold must be less than rsi_overbought")
        if config.risk_percent > 100.0:
            raise ValueError("risk_percent must be no greater than 100")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction * config.max_size_multiplier > config.max_total_exposure_fraction:
            raise ValueError("order_fraction * max_size_multiplier exceeds exposure envelope")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._atr = AverageTrueRange(int(config.atr_length))
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._pending_reversal: tuple[OrderSide, float, float] | None = None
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
            self._advance(data, emit_signal=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        signal, close, atr = self._advance(bar, emit_signal=True)
        if (
            not self._exit_pending
            and (is_long or is_short)
            and (self._stop_price <= 0.0 or self._take_profit_price <= 0.0)
            and not self._restore_bracket(is_long, atr)
        ):
            self._run_exit_latch(is_long, is_short)
            return
        if self._exit_pending or (
            (is_long or is_short) and self._bracket_hit(is_long=is_long, high=high, low=low)
        ):
            self._clear_bracket()
            self._run_exit_latch(is_long, is_short)
            return

        if signal == 0 or atr is None or self._has_pending_orders():
            return

        side = OrderSide.BUY if signal > 0 else OrderSide.SELL
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            self._pending_reversal = (side, close, atr)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close, atr)

    def _advance(self, bar: Bar, *, emit_signal: bool) -> tuple[int, float, float | None]:
        close = bar.close.as_double()
        previous_fast = self._previous_fast
        previous_slow = self._previous_slow
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        self._rsi.update_raw(close)
        self._atr.handle_bar(bar)

        signal = 0
        if (
            emit_signal
            and previous_fast is not None
            and previous_slow is not None
            and self._ema_fast.initialized
            and self._ema_slow.initialized
            and self._rsi.initialized
            and self._atr.initialized
        ):
            signal = crossover_signal(
                previous_fast,
                previous_slow,
                float(self._ema_fast.value),
                float(self._ema_slow.value),
                float(self._rsi.value),
                float(self.config.rsi_overbought),
                float(self.config.rsi_oversold),
            )

        if self._ema_fast.initialized and self._ema_slow.initialized:
            self._previous_fast = float(self._ema_fast.value)
            self._previous_slow = float(self._ema_slow.value)
        atr = float(self._atr.value) if self._atr.initialized else None
        return signal, close, atr

    # --------------------------------------------------------------- openings

    def _size_multiplier(self, price: float, atr: float) -> float | None:
        """Return the ATR risk size relative to the base budget, clamped to its bound."""
        assert self.instrument is not None
        c = self.config
        contract_multiplier = float(self.instrument.multiplier)
        risk_units = risk_sized_quantity(
            float(c.initial_capital),
            float(c.risk_percent),
            atr,
            float(c.stop_atr_multiple),
            contract_multiplier,
        )
        if risk_units is None:
            return None
        risk_notional = risk_units * price * contract_multiplier
        base_notional = float(c.initial_capital) * float(c.leverage) * float(c.order_fraction)
        return min(risk_notional / base_notional, float(c.max_size_multiplier))

    def _enter(self, side: OrderSide, close: float, atr: float) -> None:
        multiplier = self._size_multiplier(close, atr)
        if multiplier is None or multiplier <= 0.0:
            return
        quantity = self._quantity(close, multiplier)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        if side == OrderSide.BUY:
            self._stop_price = close - atr * float(self.config.stop_atr_multiple)
            self._take_profit_price = close + atr * float(self.config.take_profit_atr_multiple)
        else:
            self._stop_price = close + atr * float(self.config.stop_atr_multiple)
            self._take_profit_price = close - atr * float(self.config.take_profit_atr_multiple)

    def _quantity(self, price: float, size_multiplier: float = 1.0) -> Quantity | None:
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
                strategy_size_multiplier=size_multiplier,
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
                "strategy_size_multiplier": size_multiplier,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    # ------------------------------------------------------------ risk exits

    def _bracket_hit(self, *, is_long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _restore_bracket(self, is_long: bool, atr: float | None) -> bool:
        """Rebuild a bracket lost on restart from the cached average entry price.

        Uses ``avg_px_open -/+ stop_atr_multiple / take_profit_atr_multiple x ATR`` (entry
        maths, current ATR). Returns False without a strategy position record, a usable
        average price or a ready ATR, so the caller latch-closes the position.
        """
        positions = self._open_positions()
        avg = float(positions[0].avg_px_open) if positions else 0.0
        if avg <= 0.0 or atr is None or atr <= 0.0:
            return False
        stop = atr * float(self.config.stop_atr_multiple)
        target = atr * float(self.config.take_profit_atr_multiple)
        if is_long:
            self._stop_price, self._take_profit_price = avg - stop, avg + target
        else:
            self._stop_price, self._take_profit_price = avg + stop, avg - target
        return True

    def _clear_bracket(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short or self._open_positions():
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending_orders():
            self._exit_pending = False

    # ------------------------------------------------------------ order state

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending_orders():
            return
        self._pending_reversal = None
        self._clear_bracket()
        self._enter(*pending)

    def on_position_closed(self, event) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending_orders():
            self._exit_pending = False
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    # --------------------------------------------------------------- lifecycle

    def on_stop(self) -> None:
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema_fast.reset()
        self._ema_slow.reset()
        self._rsi.reset()
        self._atr.reset()
        self._previous_fast = None
        self._previous_slow = None
        self._clear_bracket()
        self._pending_reversal = None
        self._exit_pending = False
