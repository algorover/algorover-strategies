from __future__ import annotations

from collections import deque
from datetime import timedelta
from statistics import pstdev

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


def _ema_next(prev: float | None, value: float, period: int) -> float | None:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


class WilderAtr:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._seed: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        if self._prev_close is None:
            self._prev_close = close
            return None
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._seed.append(tr)
            if len(self._seed) < self.length:
                return None
            self.value = sum(self._seed) / self.length
            self._seed.clear()
            return self.value
        self.value = ((self.length - 1) * self.value + tr) / self.length
        return self.value

    def reset(self) -> None:
        self.value = None
        self._prev_close = None
        self._seed.clear()


class _EfiNormalizer:
    def __init__(self, ema_length: int, stdev_length: int) -> None:
        self._ema_len = ema_length
        self._stdev_len = stdev_length
        self._ema: float | None = None
        self._efi_history: deque[float] = deque(maxlen=stdev_length)

    def update(self, delta_volume: float) -> float | None:
        self._ema = _ema_next(self._ema, delta_volume, self._ema_len)
        if self._ema is None:
            return None
        self._efi_history.append(self._ema)
        if len(self._efi_history) < self._stdev_len:
            return None
        values = list(self._efi_history)
        avg = sum(values) / len(values)
        stdev = pstdev(values)
        if stdev <= 0.0:
            return 0.0
        return (self._ema - avg) / stdev

    def reset(self) -> None:
        self._ema = None
        self._efi_history.clear()


STRATEGY_SLUG = "elders-force-index-atr-trail"


class EldersForceIndexAtrTrailConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    efi_fast_length: PositiveInt = 13
    efi_long_length: PositiveInt = 50
    stdev_length: PositiveInt = 50
    num_dev: PositiveFloat = 2.0
    atr_length: PositiveInt = 14
    atr_multiplier_sl: PositiveFloat = 1.5
    trailing_tp_multiplier: PositiveFloat = 0.5
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EldersForceIndexAtrTrail(Strategy):
    """Dual EFI z-score entries with ATR ratcheting stop and take-profit.

    FMZ index 3473 (Elders-Force-Index-Quantitative-Trading-Strategy-Based-on-Standard-Deviation-and-Moving-Averages.md).
    Long when fast and slow normalized EFI both exceed ``numdev``; short when both below
    ``-numdev``. One position at a time; ATR stop and trailing take-profit refresh each
    bar like Pine ``strategy.exit``. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot; entries remain flat-only. ATR stop or
    trailing take-profit hits cancel open orders and close reduce-only through a
    persistent latch until flat with nothing pending.

    Changelog:
    - 2026-09-25: Strategy Refactor V3 managed sizing and exit latch.
    - 2026-08-14: Match Pine bar order — flat-only entries before ATR trail exits so a
      stop-out bar does not immediately re-enter while EFI z-scores stay extreme.
    """

    def __init__(self, config: EldersForceIndexAtrTrailConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.atr_multiplier_sl < 0.1:
            raise ValueError("atr_multiplier_sl must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        stdev_len = int(config.stdev_length)
        self._efi_fast = _EfiNormalizer(int(config.efi_fast_length), stdev_len)
        self._efi_long = _EfiNormalizer(int(config.efi_long_length), stdev_len)
        self._atr = WilderAtr(int(config.atr_length))
        self._prev_close: float | None = None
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
        state = self._advance(bar, trade=True)
        if state is None:
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        long_entry, short_entry, atr_val = state
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending:
            if self._latch_exit(is_long or is_short):
                return
            is_long = is_short = False

        if (
            not self._has_pending()
            and not is_long
            and not is_short
            and atr_val is not None
        ):
            sl_mult = float(self.config.atr_multiplier_sl)
            tp_mult = float(self.config.trailing_tp_multiplier)
            if long_entry:
                self._enter(OrderSide.BUY, close)
                self._stop_price = close - atr_val * sl_mult
                self._take_profit_price = close + atr_val * tp_mult
            elif short_entry:
                self._enter(OrderSide.SELL, close)
                self._stop_price = close + atr_val * sl_mult
                self._take_profit_price = close - atr_val * tp_mult

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long and atr_val is not None:
            sl_mult = float(self.config.atr_multiplier_sl)
            tp_mult = float(self.config.trailing_tp_multiplier)
            self._stop_price = max(self._stop_price, close - atr_val * sl_mult)
            self._take_profit_price = max(self._take_profit_price, close + atr_val * tp_mult)
            if low <= self._stop_price or high >= self._take_profit_price:
                self._stop_price = 0.0
                self._take_profit_price = 0.0
                self._latch_exit(True)
        elif is_short and atr_val is not None:
            sl_mult = float(self.config.atr_multiplier_sl)
            tp_mult = float(self.config.trailing_tp_multiplier)
            candidate_stop = close + atr_val * sl_mult
            candidate_tp = close - atr_val * tp_mult
            self._stop_price = min(self._stop_price, candidate_stop)
            self._take_profit_price = min(self._take_profit_price, candidate_tp)
            if high >= self._stop_price or low <= self._take_profit_price:
                self._stop_price = float("inf")
                self._take_profit_price = float("-inf")
                self._latch_exit(True)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until flat with nothing pending."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, float | None] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = float(bar.volume)

        if self._prev_close is None:
            self._prev_close = close
            return None
        delta_volume = (close - self._prev_close) * volume
        self._prev_close = close

        fast_z = self._efi_fast.update(delta_volume)
        long_z = self._efi_long.update(delta_volume)
        atr_val = self._atr.update(high, low, close)
        if fast_z is None or long_z is None or atr_val is None:
            return None

        upper = float(self.config.num_dev)
        lower = -upper
        long_entry = fast_z > upper and long_z > upper
        short_entry = fast_z < lower and long_z < lower
        if not trade:
            return None
        return long_entry, short_entry, atr_val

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
        self._efi_fast.reset()
        self._efi_long.reset()
        self._atr.reset()
        self._prev_close = None
        self._stop_price = float("inf")
        self._take_profit_price = float("-inf")
        self._exit_pending = False
