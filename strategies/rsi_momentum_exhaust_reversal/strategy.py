from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def pine_stdev(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    mean = sum(window) / length
    var = sum((x - mean) ** 2 for x in window) / length
    return var ** 0.5


STRATEGY_SLUG = "rsi-momentum-exhaust-reversal"


class RsiMomentumExhaustReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 14
    std_dev_multiplier: PositiveFloat = 1.0
    exhaustion_multiplier: PositiveFloat = 1.5
    take_profit_pct: PositiveFloat = 0.08
    stop_loss_pct: PositiveFloat = 0.32
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RsiMomentumExhaustReversal(Strategy):
    """RSI change momentum exhaustion reversal with bracket exits.

    FMZ index 3075 (High-Frequency-Reversal-Trading-Strategy-Based-on-Momentum-RSI-Indicator.md).
    Long when ``momentum > stdev(change(rsi))*mult`` and ``momentum < momentum[1]*exhaust``;
    short symmetric. Pine tick TP/SL (8/32 ticks) mapped to ``take_profit_pct`` 0.08% /
    ``stop_loss_pct`` 0.32% for crypto perps (mintick sizing not portable). Bar-close
    bracket checks approximate Pine limit/stop. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    ``calc_on_every_tick`` approximated on bar close. Managed ``order_fraction`` sizing replaces
    the source fixed quantity.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and exposure gate; the entry-close
    bracket is kept, rebuilt from the actual average entry after a restart (a net position
    without a strategy position record is closed), and exits latch reduce-only until flat.
    """

    def __init__(self, config: RsiMomentumExhaustReversalConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_equivalent_leverage is None or config.max_equivalent_leverage <= 0.0:
            raise ValueError("max_equivalent_leverage must be positive")
        if not 0.01 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.01 and below 100")
        if not 0.01 <= config.take_profit_pct < 100.0:
            raise ValueError("take_profit_pct must be at least 0.01 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = RelativeStrengthIndex(config.rsi_period, ma_type=MovingAverageType.WILDER)
        self._momentum_hist: deque[float] = deque(maxlen=int(config.rsi_period) + 5)
        self._prev_momentum: float | None = None
        self._prev_rsi: float | None = None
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

        low = bar.low.as_double()
        high = bar.high.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        exit_hit = False
        if in_position and not self._exit_pending:
            if self._stop_price <= 0.0 and not self._rebuild_levels(is_long=is_long):
                # Net position without a strategy position record: exit rather than hold unprotected.
                exit_hit = True
            elif is_long:
                exit_hit = (
                    (self._stop_price > 0.0 and low <= self._stop_price)
                    or (self._take_profit_price > 0.0 and high >= self._take_profit_price)
                )
            else:
                exit_hit = (
                    (self._stop_price > 0.0 and high >= self._stop_price)
                    or (self._take_profit_price > 0.0 and low <= self._take_profit_price)
                )
        if self._exit_pending or exit_hit:
            self._stop_price = self._take_profit_price = 0.0
            if self._latch_exit(in_position):
                self._advance(bar, trade=False)
                return
            in_position = False

        if self._has_pending():
            return
        long_sig, short_sig = self._advance(bar, trade=True)
        if in_position:
            return

        if long_sig:
            self._enter(OrderSide.BUY, close)
            self._set_bracket(close, OrderSide.BUY)
        elif short_sig:
            self._enter(OrderSide.SELL, close)
            self._set_bracket(close, OrderSide.SELL)

    def _rebuild_levels(self, *, is_long: bool) -> bool:
        """Restart path: rebuild the bracket from the actual average entry price."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        self._set_bracket(entry, OrderSide.BUY if is_long else OrderSide.SELL)
        return True

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        prior_rsi = self._prev_rsi
        prior_momentum = self._prev_momentum
        self._rsi.update_raw(bar.close.as_double())
        if not self._rsi.initialized or prior_rsi is None:
            if self._rsi.initialized:
                self._prev_rsi = float(self._rsi.value)
            return False, False

        momentum = float(self._rsi.value) - prior_rsi
        self._momentum_hist.append(momentum)
        rsi_std = pine_stdev(self._momentum_hist, int(self.config.rsi_period))
        self._prev_rsi = float(self._rsi.value)
        self._prev_momentum = momentum

        if not trade or rsi_std is None or prior_momentum is None:
            return False, False

        mult = float(self.config.std_dev_multiplier)
        exhaust = float(self.config.exhaustion_multiplier)
        threshold = rsi_std * mult
        long_sig = momentum > threshold and momentum < prior_momentum * exhaust
        short_sig = momentum < -threshold and momentum > prior_momentum * exhaust
        return long_sig, short_sig

    def _set_bracket(self, entry: float, side: OrderSide) -> None:
        tp = float(self.config.take_profit_pct) / 100.0
        sl = float(self.config.stop_loss_pct) / 100.0
        if side == OrderSide.BUY:
            self._take_profit_price = entry * (1.0 + tp)
            self._stop_price = entry * (1.0 - sl)
        else:
            self._take_profit_price = entry * (1.0 - tp)
            self._stop_price = entry * (1.0 + sl)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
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
        self._exit_pending = False
        self._momentum_hist.clear()
        self._prev_momentum = None
        self._prev_rsi = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
