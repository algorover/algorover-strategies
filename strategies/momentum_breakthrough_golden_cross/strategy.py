from __future__ import annotations

from datetime import datetime, timedelta, timezone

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
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "momentum-breakthrough-golden-cross"


class MomentumBreakthroughGoldenCrossConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 5
    slow_length: PositiveInt = 13
    signal_length: PositiveInt = 9
    ema_length: PositiveInt = 21
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 50.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class MomentumBreakthroughGoldenCross(Strategy):
    """Long-only Monday MACD zero-cross strategy with RSI and EMA exits.

    This ports FMZ strategy 440313 on its source one-hour bars. A long entry is
    submitted after the MACD line crosses above zero on Monday while RSI is
    above its threshold. The position closes when price crosses below the EMA
    or the MACD line crosses below zero. Pine market orders are represented by
    market orders submitted after the completed signal bar.

    Managed runtime contract (Strategy Refactor V3): the legacy ``notional_fraction``
    0.1 of account balance maps to ``order_fraction`` 0.1 of ``initial_capital`` at
    leverage 1, sized by the shared capital-fraction decision with the Runtime exposure
    snapshot; entries open only from flat with nothing pending. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar low breaches the percentage below the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending; no entry on that
    path. A position without a strategy position record (for example after a restart)
    is closed.
    """

    def __init__(self, config: MomentumBreakthroughGoldenCrossConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        if config.rsi_overbought > 100.0:
            raise ValueError("rsi_overbought must be <= 100")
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
        self._macd_fast = ExponentialMovingAverage(int(config.fast_length))
        self._macd_slow = ExponentialMovingAverage(int(config.slow_length))
        self._macd_signal = ExponentialMovingAverage(int(config.signal_length))
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._rsi = RelativeStrengthIndex(
            int(config.rsi_length),
            ma_type=MovingAverageType.WILDER,
        )
        self._previous_macd: float | None = None
        self._previous_close: float | None = None
        self._previous_ema: float | None = None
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
        if self._risk_exit(bar):
            return
        if signals is None or self._has_pending():
            return

        buy_signal, sell_signal = signals
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)

        # The source evaluates its close after its entry, so an exit condition
        # prevents a new position from remaining open on the same signal bar.
        if sell_signal:
            if is_long:
                self.close_all_positions(instrument_id, reduce_only=True)
            return
        if buy_signal and not self._is_in_position():
            self._enter(OrderSide.BUY, bar.close.as_double())

    def _advance(self, bar: Bar) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        self._ema.update_raw(close)
        self._rsi.update_raw(close)

        if not (
            self._macd_fast.initialized
            and self._macd_slow.initialized
            and self._ema.initialized
            and self._rsi.initialized
        ):
            return None

        macd = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd)
        ema = float(self._ema.value)
        rsi = float(self._rsi.value) * 100.0
        is_monday = self._is_utc_monday(bar.ts_event)
        signals = self.signal_from_values(
            previous_macd=self._previous_macd,
            macd=macd,
            previous_close=self._previous_close,
            close=close,
            previous_ema=self._previous_ema,
            ema=ema,
            rsi=rsi,
            rsi_overbought=float(self.config.rsi_overbought),
            is_monday=is_monday,
        )
        self._previous_macd = macd
        self._previous_close = close
        self._previous_ema = ema
        return signals

    @staticmethod
    def signal_from_values(
        *,
        previous_macd: float | None,
        macd: float,
        previous_close: float | None,
        close: float,
        previous_ema: float | None,
        ema: float,
        rsi: float,
        rsi_overbought: float,
        is_monday: bool,
    ) -> tuple[bool, bool]:
        """Return the source-compatible ``(buy, sell)`` signal pair."""
        macd_cross_up = previous_macd is not None and previous_macd <= 0.0 < macd
        macd_cross_down = previous_macd is not None and previous_macd >= 0.0 > macd
        ema_cross_down = (
            previous_close is not None
            and previous_ema is not None
            and previous_close >= previous_ema
            and close < ema
        )
        buy = macd_cross_up and is_monday and rsi > rsi_overbought
        sell = ema_cross_down or macd_cross_down
        return buy, sell

    @staticmethod
    def _is_utc_monday(timestamp_ns: int) -> bool:
        timestamp = datetime.fromtimestamp(timestamp_ns / 1_000_000_000, tz=timezone.utc)
        return timestamp.weekday() == 0

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _quantity(self, price: float):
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

    def _is_in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )

    def _risk_exit(self, bar: Bar) -> bool:
        """Run the percent stop and exit latch; True while the exit is still in progress."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, checked on a completed bar."""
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._ema.reset()
        self._rsi.reset()
        self._previous_macd = None
        self._previous_close = None
        self._previous_ema = None
        self._exit_pending = False
        self._deferred_entry = None
