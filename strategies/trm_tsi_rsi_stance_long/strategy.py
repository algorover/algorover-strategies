from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "trm-tsi-rsi-stance-long"


class _WilderRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value = 0.0
        self._pending: list[float] = []
        self._ready = False

    def update(self, src: float) -> float | None:
        if not self._ready:
            self._pending.append(src)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            self._ready = True
            return self.value
        self.value = ((self.length - 1) * self.value + src) / self.length
        return self.value

    def reset(self) -> None:
        self.value = 0.0
        self._pending.clear()
        self._ready = False


class TrmTsiRsiStanceLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    tsi_long: PositiveInt = 25
    tsi_short: PositiveInt = 5
    tsi_signal_length: PositiveInt = 14
    rsi_length: PositiveInt = 5
    rsi_buy_level: PositiveFloat = 50.0
    rsi_sell_level: PositiveFloat = 50.0
    warmup_days: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class TrmTsiRsiStanceLong(Strategy):
    """TSI above signal and RSI above 50 opens long; mirrored stance closes.

    FMZ index 4964 (真实相对运动MA均线策略True-Relative-Movement-Moving-Average-Strategy.md).
    Executable Pine v4: ``TRM_Buy = (tsi_value > TSI_Signal_Line) and (rsi > 50)``;
    ``TRM_Sell = (tsi_value < TSI_Signal_Line) and (rsi < 50)``; long entry on buy
    stance, ``strategy.close`` on sell stance. TSI uses long 25 / short 5 / signal 14;
    RSI length 5 on Pine RMA scale 0–100. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``.
    Changelog 2026-08-20: initial port.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). The
    added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar breaches the percentage from the actual average entry, then latches
    until flat with nothing pending.
    """

    def __init__(self, config: TrmTsiRsiStanceLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._pc_smooth1 = ExponentialMovingAverage(int(config.tsi_long))
        self._pc_smooth2 = ExponentialMovingAverage(int(config.tsi_short))
        self._abs_smooth1 = ExponentialMovingAverage(int(config.tsi_long))
        self._abs_smooth2 = ExponentialMovingAverage(int(config.tsi_short))
        self._tsi_signal = ExponentialMovingAverage(int(config.tsi_signal_length))
        self._rsi_up = _WilderRma(int(config.rsi_length))
        self._rsi_down = _WilderRma(int(config.rsi_length))
        self._prev_close: float | None = None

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
        signals = self._signals(bar)
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = in_position = False
        if self._has_pending():
            return
        if signals["long"] and not in_position:
            self._enter(OrderSide.BUY, close)
        elif is_long and signals["exit_long"]:
            self.close_all_positions(trade_id, reduce_only=True)

    def _signals(self, bar: Bar) -> dict[str, bool]:
        buy_stance, sell_stance = self._advance(bar, trade=True)
        return {"long": buy_stance, "short": False, "exit_long": sell_stance, "exit_short": False}

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        prev_close = self._prev_close
        self._prev_close = close
        buy_stance = sell_stance = False
        if prev_close is None:
            return buy_stance, sell_stance

        pc = close - prev_close
        self._pc_smooth1.update_raw(pc)
        if self._pc_smooth1.initialized:
            self._pc_smooth2.update_raw(self._pc_smooth1.value)
        self._abs_smooth1.update_raw(abs(pc))
        if self._abs_smooth1.initialized:
            self._abs_smooth2.update_raw(self._abs_smooth1.value)
        if not self._pc_smooth2.initialized or not self._abs_smooth2.initialized:
            return buy_stance, sell_stance

        denom = self._abs_smooth2.value
        tsi_value = 0.0 if denom == 0.0 else 100.0 * self._pc_smooth2.value / denom
        self._tsi_signal.update_raw(tsi_value)
        if not self._tsi_signal.initialized:
            return buy_stance, sell_stance

        signal_val = float(self._tsi_signal.value)
        change_up = max(close - prev_close, 0.0)
        change_down = max(prev_close - close, 0.0)
        up_r = self._rsi_up.update(change_up)
        down_r = self._rsi_down.update(change_down)
        if up_r is None or down_r is None:
            return buy_stance, sell_stance

        if down_r == 0.0:
            rsi = 100.0
        elif up_r == 0.0:
            rsi = 0.0
        else:
            rsi = 100.0 - (100.0 / (1.0 + up_r / down_r))

        buy_level = float(self.config.rsi_buy_level)
        sell_level = float(self.config.rsi_sell_level)
        buy_stance = tsi_value > signal_val and rsi > buy_level
        sell_stance = tsi_value < signal_val and rsi < sell_level
        return buy_stance, sell_stance

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= entry * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= entry * (100.0 + pct)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._pc_smooth1.reset()
        self._pc_smooth2.reset()
        self._abs_smooth1.reset()
        self._abs_smooth2.reset()
        self._tsi_signal.reset()
        self._rsi_up.reset()
        self._rsi_down.reset()
        self._prev_close = None
        self._exit_pending = False
        self._deferred_entry = None
