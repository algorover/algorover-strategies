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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "gradual-ma-efi-momentum-flip"


class _RollingSma:
    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)

    @property
    def initialized(self) -> bool:
        return len(self._values) >= self.period

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if not self.initialized:
            return None
        return sum(self._values) / len(self._values)

    def reset(self) -> None:
        self._values.clear()


class GradualMaEfiMomentumFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_low_length: PositiveInt = 18
    ma_high_length: PositiveInt = 18
    ma_mid_length: PositiveInt = 26
    ma_fast_length: PositiveInt = 36
    ma_slow_length: PositiveInt = 78
    ma_anchor_length: PositiveInt = 1500
    ma_exit_length: PositiveInt = 58
    ma_desv_length: PositiveInt = 2
    ma_short_filter_length: PositiveInt = 14
    efi_long_entry_max: float = 9.0
    efi_short_entry_min: float = 9.0
    efi_long_exit_min: float = 22000.0
    efi_short_exit_max: float = 14000.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class GradualMaEfiMomentumFlip(Strategy):
    """Multi-MA slope + EFI money-flow trend entries with signal closes.

    FMZ index 4871 (渐变均线趋势跟踪策略Gradual-Moving-Average-Trend-Following-Strategy.md).
    Long when low/high SMAs rise, ``ma36-ma78`` MACD spread is positive and rising,
    close above ``sma26``, EFI average below 9, close above ``sma1500``. Close long
    when EFI exceeds 22000 and close drops below ``sma58``. Short uses mirrored rules
    plus ``sma14 > desv`` on exit. RSI/divergence plots are display-only. Source
    ``period: 1h``; ``warmup_days=90`` so ``sma1500`` can initialize in the engine window.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite entry (or an entry on the bar whose signal
    exit closed the position) closes reduce-only first and defers the entry until
    ``on_position_closed`` proves the account flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: GradualMaEfiMomentumFlipConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ma1 = _RollingSma(int(config.ma_low_length))
        self._ma2 = _RollingSma(int(config.ma_high_length))
        self._ma3 = _RollingSma(int(config.ma_mid_length))
        self._ma4 = _RollingSma(int(config.ma_fast_length))
        self._ma5 = _RollingSma(int(config.ma_slow_length))
        self._ma7 = _RollingSma(int(config.ma_anchor_length))
        self._ma8 = _RollingSma(int(config.ma_exit_length))
        self._ma10 = _RollingSma(int(config.ma_desv_length))
        self._ma11 = _RollingSma(int(config.ma_short_filter_length))
        self._prev_close: float | None = None
        self._prev_ma1: float | None = None
        self._prev_ma2: float | None = None
        self._prev_macd: float | None = None
        self._prev_px_ma10: float | None = None
        self._prev_efi: float | None = None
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return

        long_entry, long_exit, short_entry, short_exit = signals
        close = bar.close.as_double()
        closing = False

        if is_long and long_exit:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
            closing = True

        if is_short and short_exit:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_short = False
            closing = True

        side: OrderSide | None = None
        if long_entry and not is_long:
            side = OrderSide.BUY
        elif short_entry and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if in_position:
            # Open only after the existing position is actually closed.
            self._deferred_entry = (side, close)
            if not closing:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Check the loss exit from the actual average entry price (restart safe)."""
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        volume = bar.volume.as_double()
        px = close

        ma1 = self._ma1.update(low)
        ma2 = self._ma2.update(high)
        ma3 = self._ma3.update(close)
        ma4 = self._ma4.update(close)
        ma5 = self._ma5.update(close)
        ma7 = self._ma7.update(close)
        ma8 = self._ma8.update(close)
        ma10 = self._ma10.update(close)
        ma11 = self._ma11.update(close)

        if None in (ma1, ma2, ma3, ma4, ma5, ma7, ma8, ma10, ma11):
            return None

        macd = float(ma4) - float(ma5)
        efi = 0.0
        if self._prev_close is not None:
            efi = (self._prev_close - close) * volume / 1000.0
        efi_indicador = efi
        if self._prev_efi is not None:
            efi_indicador = (self._prev_efi + efi) / 2.0

        px_ma10 = px - float(ma10)
        desv = 0.0
        if self._prev_px_ma10 is not None:
            c2 = ((px_ma10 * px_ma10) + (self._prev_px_ma10 * self._prev_px_ma10)) / 2.0
            desv = sqrt(c2) / 10.0

        prev_ma1 = self._prev_ma1
        prev_ma2 = self._prev_ma2
        prev_macd = self._prev_macd

        long_entry = False
        long_exit = False
        short_entry = False
        short_exit = False

        if prev_ma1 is not None and prev_ma2 is not None and prev_macd is not None:
            long_entry = (
                prev_ma1 < float(ma1)
                and prev_ma2 < float(ma2)
                and macd > 0.0
                and px > float(ma3)
                and efi_indicador < float(self.config.efi_long_entry_max)
                and px > float(ma7)
                and prev_macd < macd
            )
            long_exit = efi_indicador > float(self.config.efi_long_exit_min) and px < float(ma8)
            short_entry = (
                prev_ma1 > float(ma1)
                and prev_ma2 > float(ma2)
                and macd < 0.0
                and px < float(ma3)
                and efi_indicador > float(self.config.efi_short_entry_min)
                and prev_macd > macd
            )
            short_exit = (
                efi_indicador < float(self.config.efi_short_exit_max)
                and px > float(ma8)
                and float(ma11) > desv
            )

        self._prev_ma1 = float(ma1)
        self._prev_ma2 = float(ma2)
        self._prev_macd = macd
        self._prev_efi = efi
        self._prev_close = close
        self._prev_px_ma10 = px_ma10

        if not trade or prev_ma1 is None:
            return None
        return long_entry, long_exit, short_entry, short_exit

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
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
        for sma in (
            self._ma1,
            self._ma2,
            self._ma3,
            self._ma4,
            self._ma5,
            self._ma7,
            self._ma8,
            self._ma10,
            self._ma11,
        ):
            sma.reset()
        self._prev_close = None
        self._prev_ma1 = None
        self._prev_ma2 = None
        self._prev_macd = None
        self._prev_px_ma10 = None
        self._prev_efi = None
        self._exit_pending = False
        self._deferred_entry = None
