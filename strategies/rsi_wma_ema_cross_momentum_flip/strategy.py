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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-wma-ema-cross-momentum-flip"


class _WilderRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._pending: list[float] = []

    def update(self, src: float) -> float | None:
        if self.value is None:
            self._pending.append(src)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            return self.value
        self.value = ((self.length - 1) * self.value + src) / self.length
        return self.value

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def reset(self) -> None:
        self.value = None
        self._pending.clear()


class _PineRsi:
    def __init__(self, period: int) -> None:
        self._gains = _WilderRma(period)
        self._losses = _WilderRma(period)
        self._prev_close: float | None = None
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, close: float) -> float | None:
        if self._prev_close is None:
            self._prev_close = close
            return None
        change = close - self._prev_close
        up = self._gains.update(max(change, 0.0))
        down = self._losses.update(max(-change, 0.0))
        if up is not None and down is not None:
            if down == 0.0:
                self.value = 100.0
            elif up == 0.0:
                self.value = 0.0
            else:
                self.value = 100.0 - 100.0 / (1.0 + up / down)
        self._prev_close = close
        return self.value

    def reset(self) -> None:
        self._gains.reset()
        self._losses.reset()
        self._prev_close = None
        self.value = None


class _WmaSeries:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._values: deque[float] = deque(maxlen=period)
        self._weight_sum = period * (period + 1) / 2

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.period:
            return None
        self.value = sum(
            weight * item for weight, item in enumerate(self._values, start=1)
        ) / self._weight_sum
        return self.value

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def reset(self) -> None:
        self.value = None
        self._values.clear()


class RsiWmaEmaCrossMomentumFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    wma_length: PositiveInt = 45
    ema_length: PositiveInt = 89
    rsi_long_max: PositiveFloat = 50.0
    rsi_short_min: PositiveFloat = 50.0
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class RsiWmaEmaCrossMomentumFlip(Strategy):
    """RSI-series WMA/EMA crossover momentum flip with RSI filter.

    FMZ index 4229 (Multi-Technical-Indicator-Crossover-Momentum-Trend-Following-Strategy.md).
    Long on WMA cross above EMA of RSI when RSI<50; short on crossunder when RSI>50.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing (``order_fraction``) replaces
    the balance-based ``notional_fraction``; reversals close reduce-only first and open only
    once flat; an added ``stop_loss_pct`` from the average fill latches reduce-only closes.
    """

    def __init__(self, config: RsiWmaEmaCrossMomentumFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._exit_pending = False
        self._pending_entry_side: OrderSide | None = None
        self._pending_entry_price = 0.0
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = _PineRsi(int(config.rsi_length))
        self._wma = _WmaSeries(int(config.wma_length))
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._prev_wma = 0.0
        self._prev_ema = 0.0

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
        # Risk exit runs before indicator readiness and pending-order checks.
        if self._exit_pending or self._stop_hit(bar, side):
            self._latch_exit(side)
            return
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        close = bar.close.as_double()
        if long_sig and side != 1:
            self._reverse_to(OrderSide.BUY, side, close)
        elif short_sig and side != -1:
            self._reverse_to(OrderSide.SELL, side, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        rsi = self._rsi.update(close)
        if rsi is None or not self._rsi.initialized:
            return None
        wma = self._wma.update(rsi)
        self._ema.update_raw(rsi)
        if wma is None or not self._wma.initialized or not self._ema.initialized:
            return None
        ema = float(self._ema.value)
        crossed_over = self._prev_wma <= self._prev_ema and wma > ema
        crossed_under = self._prev_wma >= self._prev_ema and wma < ema
        long_sig = crossed_over and rsi < float(self.config.rsi_long_max)
        short_sig = crossed_under and rsi > float(self.config.rsi_short_min)
        self._prev_wma = wma
        self._prev_ema = ema
        if not trade:
            return None
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self._pending_entry_side = None
        self.cancel_all_orders(self.config.instrument_id)
        if side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _reverse_to(self, order_side: OrderSide, side: int, price: float) -> None:
        """Close-then-open: the replacement is sized only once the account is flat."""
        if side != 0:
            self._pending_entry_side = order_side
            self._pending_entry_price = price
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._pending_entry_side = None
        self._enter(order_side, price)

    def on_position_closed(self, event) -> None:
        order_side = self._pending_entry_side
        if order_side is None or self._exit_pending:
            return
        if self._side() != 0 or self._has_pending():
            return
        self._pending_entry_side = None
        self._enter(order_side, self._pending_entry_price)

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
        self._pending_entry_side = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._rsi.reset()
        self._wma.reset()
        self._ema.reset()
        self._prev_wma = 0.0
        self._prev_ema = 0.0
        self._exit_pending = False
        self._pending_entry_side = None
