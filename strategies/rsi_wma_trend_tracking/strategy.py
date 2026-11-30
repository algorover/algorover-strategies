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


STRATEGY_SLUG = "rsi-wma-trend-tracking"


class RsiWmaTrendTrackingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 2
    oversold: float = 10.0
    overbought: float = 90.0
    wma_length: PositiveInt = 50
    enable_long_trades: bool = True
    enable_long_exit: bool = True
    enable_short_trades: bool = False
    enable_short_exit: bool = False
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class _RsiWmaSignalState:
    """Calculate Pine-compatible RSI, RMA, and weighted moving averages."""

    def __init__(self, rsi_length: int, wma_length: int) -> None:
        self.rsi_length = rsi_length
        self.wma_length = wma_length
        self._previous_close: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self._rsi_values: deque[float] = deque(maxlen=2)
        self._close_values: deque[float] = deque(maxlen=wma_length)
        self.previous_smoothed_rsi: float | None = None
        self.previous_close: float | None = None
        self.previous_wma: float | None = None

    @staticmethod
    def _wma(values: deque[float]) -> float:
        weights = range(1, len(values) + 1)
        return sum(value * weight for value, weight in zip(values, weights)) / sum(weights)

    def _rsi(self, close: float) -> float | None:
        if self._previous_close is None:
            self._previous_close = close
            return None

        change = close - self._previous_close
        self._previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)

        if self._average_gain is None or self._average_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self.rsi_length:
                return None
            self._average_gain = sum(self._seed_gains) / self.rsi_length
            self._average_loss = sum(self._seed_losses) / self.rsi_length
        else:
            length = self.rsi_length
            self._average_gain = (self._average_gain * (length - 1) + gain) / length
            self._average_loss = (self._average_loss * (length - 1) + loss) / length

        if self._average_loss == 0.0:
            return 100.0
        if self._average_gain == 0.0:
            return 0.0
        strength = self._average_gain / self._average_loss
        return 100.0 - 100.0 / (1.0 + strength)

    def update(
        self,
        close: float,
        oversold: float,
        overbought: float,
    ) -> tuple[bool, bool, bool, bool]:
        """Return long entry, short entry, long exit, and short exit signals."""
        rsi = self._rsi(close)
        smoothed_rsi: float | None = None
        if rsi is not None:
            self._rsi_values.append(rsi)
            if len(self._rsi_values) == 2:
                smoothed_rsi = self._wma(self._rsi_values)

        self._close_values.append(close)
        wma = self._wma(self._close_values) if len(self._close_values) == self.wma_length else None

        long_entry = (
            smoothed_rsi is not None
            and self.previous_smoothed_rsi is not None
            and smoothed_rsi < oversold
            and self.previous_smoothed_rsi >= oversold
        )
        short_entry = (
            smoothed_rsi is not None
            and self.previous_smoothed_rsi is not None
            and smoothed_rsi < overbought
            and self.previous_smoothed_rsi >= overbought
        )
        long_exit = (
            wma is not None
            and self.previous_wma is not None
            and self.previous_close is not None
            and close > wma
            and self.previous_close <= self.previous_wma
        )
        short_exit = (
            wma is not None
            and self.previous_wma is not None
            and self.previous_close is not None
            and close < wma
            and self.previous_close >= self.previous_wma
        )

        if smoothed_rsi is not None:
            self.previous_smoothed_rsi = smoothed_rsi
        self.previous_close = close
        if wma is not None:
            self.previous_wma = wma
        return long_entry, short_entry, long_exit, short_exit

    def reset(self) -> None:
        self.__init__(self.rsi_length, self.wma_length)


class RsiWmaTrendTracking(Strategy):
    """Port FMZ 439237 RSI/WMA bar-close signals without adding filters.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing (``order_fraction``) replaces
    the balance-based ``notional_fraction``; an added ``stop_loss_pct`` from the average fill
    latches reduce-only closes until flat. Opposite entries still only close the position.
    """

    def __init__(self, config: RsiWmaTrendTrackingConfig) -> None:
        super().__init__(config)
        if not 0.0 <= config.oversold <= 100.0:
            raise ValueError("oversold must be between 0 and 100")
        if not 0.0 <= config.overbought <= 100.0:
            raise ValueError("overbought must be between 0 and 100")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _RsiWmaSignalState(int(config.rsi_length), int(config.wma_length))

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
        side = self._side()
        # Risk exit runs before signal and pending-order checks.
        if self._exit_pending or self._stop_hit(bar, side):
            self._latch_exit(side)
            return
        if signals is None:
            return

        long_entry, short_entry, long_exit, short_exit = signals
        instrument_id = self.config.instrument_id
        is_long = side > 0
        is_short = side < 0

        if is_long and self.config.enable_long_exit and long_exit:
            self.close_all_positions(instrument_id, reduce_only=True)
            return
        if is_short and self.config.enable_short_exit and short_exit:
            self.close_all_positions(instrument_id, reduce_only=True)
            return
        if self._has_pending():
            return
        close = bar.close.as_double()
        if self.config.enable_long_trades and long_entry and not is_long:
            if is_short:
                self.close_all_positions(instrument_id, reduce_only=True)
            else:
                self._enter(OrderSide.BUY, close)
        elif self.config.enable_short_trades and short_entry and not is_short:
            if is_long:
                self.close_all_positions(instrument_id, reduce_only=True)
            else:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool] | None:
        signals = self._signals.update(
            bar.close.as_double(),
            float(self.config.oversold),
            float(self.config.overbought),
        )
        return signals if trade else None

    def _has_pending(self) -> bool:
        instrument_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _stop_hit(self, bar: Bar, side: int) -> bool:
        """Percent stop from the actual average fill; also covers a restarted position."""
        if side == 0:
            return False
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # A net position without a strategy position record is closed, never held.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if side > 0:
            return bar.low.as_double() * 100.0 <= entry * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= entry * (100.0 + pct)

    def _latch_exit(self, side: int) -> None:
        """Cancel orders and keep closing until actually flat with nothing pending."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals.reset()
        self._exit_pending = False
