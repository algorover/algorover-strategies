from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "triple-moving-average-quantitative-strategy"


class TripleMovingAverageQuantitativeStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    bollinger_length: PositiveInt = 20
    bollinger_multiplier: PositiveFloat = 2.0
    rsi_oversold: PositiveFloat = 40.0
    rsi_overbought: PositiveFloat = 65.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0007513
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00093


class TripleMovingAverageQuantitativeStrategy(Strategy):
    """Port the execution-active default mode from FMZ strategy 433095.

    Although the source plots several moving averages, its default strategy selector is RSI.
    It enters long below the oversold threshold and enters short above the overbought threshold
    or when close crosses above the upper Bollinger band. Same-direction signals are ignored to
    match Pine's default no-pyramiding behavior. Its daily period maps to
    ``1-DAY-LAST-EXTERNAL``.

    Managed runtime (Strategy Refactor V3): every opening is one ``capital_fraction_decision``
    of ``order_fraction`` (legacy fixed 1 SOL) against the Runtime exposure snapshot. An
    opposite signal closes the old side reduce-only first and opens the new side only from
    ``on_position_closed`` once flat with no pending orders. The source has no stop, so a
    ``stop_loss_pct`` loss exit from the actual average fill is checked on completed bars and
    closes through a persistent exit latch (cancel orders, reduce-only close until flat with
    nothing pending). A position without an average price is latch-closed.
    """

    def __init__(self, config: TripleMovingAverageQuantitativeStrategyConfig) -> None:
        super().__init__(config)
        if config.rsi_oversold >= config.rsi_overbought:
            raise ValueError("rsi_oversold must be less than rsi_overbought")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = RelativeStrengthIndex(
            int(config.rsi_length),
            ma_type=MovingAverageType.WILDER,
        )
        self._closes: deque[float] = deque(maxlen=int(config.bollinger_length))
        self._previous_close: float | None = None
        self._previous_upper: float | None = None
        self._exit_pending = False
        self._deferred_entry: OrderSide | None = None
        self._last_close = 0.0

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
        signals = self._advance(bar, trade=True)
        self._deferred_entry = None
        self._last_close = bar.close.as_double()
        if self._exit_pending and self._latch_exit():
            return
        if self._stop_hit(bar):
            self._latch_exit()
            return
        if signals is None or self._has_pending_orders():
            return
        long_signal, short_signal = signals
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if long_signal and not is_long:
            self._enter_or_reverse(OrderSide.BUY, is_short)
        elif short_signal and not is_short:
            self._enter_or_reverse(OrderSide.SELL, is_long)

    def _enter_or_reverse(self, side: OrderSide, opposite_open: bool) -> None:
        if opposite_open:
            # Close the old side first; the new side opens only once actually flat.
            self._deferred_entry = side
            self._close_position()
            return
        self._enter(side)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        side = self._deferred_entry
        if side is None or self._exit_pending:
            return
        if not self._is_flat() or self._has_pending_orders():
            return
        self._deferred_entry = None
        self._enter(side)

    def _stop_hit(self, bar: Bar) -> bool:
        """Return True when the completed bar breached the stop from the actual average."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if not is_long and not is_short:
            return False
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        average = float(positions[0].avg_px_open) if positions else 0.0
        if average <= 0.0:
            return True  # untracked position: fail closed
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= average * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= average * (100.0 + pct)

    def _latch_exit(self) -> bool:
        """Cancel orders and keep closing reduce-only until flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if not self._is_flat():
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not (
            self.portfolio.is_net_long(self.config.instrument_id)
            or self.portfolio.is_net_short(self.config.instrument_id)
        )

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        self._rsi.update_raw(close)
        self._closes.append(close)
        if not self._rsi.initialized or len(self._closes) < int(self.config.bollinger_length):
            self._previous_close = close
            return None

        upper = self._bollinger_upper()
        signals = self._signal_values(
            rsi=float(self._rsi.value),
            close=close,
            upper=upper,
            previous_close=self._previous_close,
            previous_upper=self._previous_upper,
        )
        self._previous_close = close
        self._previous_upper = upper
        return signals if trade else (False, False)

    def _bollinger_upper(self) -> float:
        values = list(self._closes)
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        return mean + float(self.config.bollinger_multiplier) * sqrt(variance)

    def _signal_values(
        self,
        *,
        rsi: float,
        close: float,
        upper: float,
        previous_close: float | None,
        previous_upper: float | None,
    ) -> tuple[bool, bool]:
        crossed_upper = (
            previous_close is not None
            and previous_upper is not None
            and close > upper
            and previous_close <= previous_upper
        )
        return (
            rsi < float(self.config.rsi_oversold),
            rsi > float(self.config.rsi_overbought) or crossed_upper,
        )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide) -> None:
        quantity = self._qty(self._last_close)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float):
        """Size one opening order from the Runtime exposure snapshot."""
        assert self.instrument is not None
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
    def _close_position(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_reset(self) -> None:
        self._rsi.reset()
        self._closes.clear()
        self._previous_close = None
        self._previous_upper = None
        self._exit_pending = False
        self._deferred_entry = None
        self._last_close = 0.0
