from __future__ import annotations

from collections import deque
from datetime import timedelta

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


STRATEGY_SLUG = "turtle-atr-pyramid-skip-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class TurtleAtrPyramidSkipFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 20
    short_entry_length: PositiveInt = 20
    long_entry_length: PositiveInt = 55
    leave_length: PositiveInt = 10
    stop_atr_multiple: PositiveFloat = 2.0
    pyramid_atr_multiple: PositiveFloat = 0.5
    max_units: PositiveInt = 4
    pyramid_leg_fraction: PositiveFloat = 0.06
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.576


class TurtleAtrPyramidSkipFlip(Strategy):
    """MyLanguage turtle demo with ATR sizing, pyramiding, and failure skip.

    FMZ index 5778 (麦语言海龟策略体验.md). Dual Donchian entries (20 with
    post-stop skip filter, 55 always), pyramid adds every 0.5×ATR up to 4 units,
    2×ATR stop, and 10-bar successful exit channel. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. ATR share sizing replaced by ``order_fraction`` /
    ``pyramid_leg_fraction``.
    Review 2026-08-21: ATR uses simple MA(TR) like MyLanguage ``MA``; successful exits
    cross high/low through the leave channel, not close.

    Managed runtime (Strategy Refactor V3): the first unit is one ``capital_fraction_decision``
    of ``order_fraction`` (legacy ``notional_fraction`` 0.30 of the account balance) and each
    of the at most ``max_units - 1`` adds uses the bounded multiplier
    ``pyramid_leg_fraction / order_fraction``, always against the Runtime exposure snapshot
    (filled units and reserved orders count). The ATR stop and leave-channel exits cancel
    orders and close reduce-only through a persistent latch until flat with nothing
    pending. After a restart the unit count is unknown, so no units are added to the open
    position; a position without an average price is latch-closed.
    """

    def __init__(self, config: TurtleAtrPyramidSkipFlipConfig) -> None:
        super().__init__(config)
        if config.stop_atr_multiple < 0.1:
            raise ValueError("stop_atr_multiple must be >= 0.1")
        if config.pyramid_leg_fraction > config.order_fraction:
            raise ValueError("pyramid_leg_fraction must not exceed order_fraction")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        total = float(config.order_fraction) + float(config.pyramid_leg_fraction) * (
            int(config.max_units) - 1
        )
        if total > float(config.max_total_exposure_fraction):
            raise ValueError("first unit + pyramid legs exceed max_total_exposure_fraction")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        max_len = max(
            config.atr_period,
            config.short_entry_length,
            config.long_entry_length,
            config.leave_length,
        )
        self._highs: deque[float] = deque(maxlen=max_len + 1)
        self._lows: deque[float] = deque(maxlen=max_len + 1)
        self._prev_close: float | None = None
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._atr: float | None = None
        atr_len = int(config.atr_period)
        self._tr_window: deque[float] = deque(maxlen=atr_len)
        self._last_failure = True
        self._units = 0
        self._last_entry_price = 0.0
        self._entry_basis = 0.0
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
        levels = self._advance(bar, trade=False)
        if self._exit_pending and self._latch_exit():
            return
        if levels is None:
            return

        close = bar.close.as_double()
        prev_close = levels["prev_close"]
        atr = levels["atr"]
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        flat = not is_long and not is_short

        need_stop = False
        need_leave = False
        avg_entry = self._avg_entry()
        if (is_long or is_short) and (avg_entry is None or avg_entry <= 0.0):
            self._latch_exit()  # untracked position: fail closed
            return
        if (is_long or is_short) and self._units == 0:
            self._units = int(self.config.max_units)  # restart: unit count unknown, no adds
        if is_long and avg_entry is not None:
            need_stop = close <= avg_entry - float(self.config.stop_atr_multiple) * atr
            need_leave = _crossed_under(
                levels["prev_low"],
                levels["leave_low"],
                levels["low"],
                levels["leave_low"],
            )
        elif is_short and avg_entry is not None:
            need_stop = close >= avg_entry + float(self.config.stop_atr_multiple) * atr
            need_leave = _crossed_over(
                levels["prev_high"],
                levels["leave_high"],
                levels["high"],
                levels["leave_high"],
            )

        if need_stop or need_leave:
            self._last_failure = need_stop
            self._latch_exit()
            return

        if self._has_pending():
            return

        if is_long and self._units < int(self.config.max_units):
            if close >= self._last_entry_price + float(self.config.pyramid_atr_multiple) * atr:
                self._add_unit(OrderSide.BUY, close, atr)
        elif is_short and self._units < int(self.config.max_units):
            if close <= self._last_entry_price - float(self.config.pyramid_atr_multiple) * atr:
                self._add_unit(OrderSide.SELL, close, atr)

        if not flat or self._has_pending():
            return

        short_long = _crossed_over(prev_close, levels["short_high"], close, levels["short_high"])
        short_short = _crossed_under(prev_close, levels["short_low"], close, levels["short_low"])
        long_long = _crossed_over(prev_close, levels["long_high"], close, levels["long_high"])
        long_short = _crossed_under(prev_close, levels["long_low"], close, levels["long_low"])

        if short_long and self._last_failure:
            self._open_unit(OrderSide.BUY, close)
        elif short_short and self._last_failure:
            self._open_unit(OrderSide.SELL, close)
        elif long_long:
            self._open_unit(OrderSide.BUY, close)
        elif long_short:
            self._open_unit(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_highs = list(self._highs)
        prev_lows = list(self._lows)
        prev_close = self._prev_close if self._prev_close is not None else close
        prev_high = self._prev_high if self._prev_high is not None else high
        prev_low = self._prev_low if self._prev_low is not None else low

        if self._prev_close is not None:
            tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
            self._tr_window.append(tr)
            period = int(self.config.atr_period)
            if len(self._tr_window) == period:
                self._atr = sum(self._tr_window) / period

        self._highs.append(high)
        self._lows.append(low)
        self._prev_close = close
        self._prev_high = high
        self._prev_low = low
        if self._atr is None:
            return None

        short_len = int(self.config.short_entry_length)
        long_len = int(self.config.long_entry_length)
        leave_len = int(self.config.leave_length)
        if len(prev_highs) < long_len or len(prev_lows) < long_len:
            return None

        return {
            "atr": self._atr,
            "prev_close": prev_close,
            "prev_high": prev_high,
            "prev_low": prev_low,
            "high": high,
            "low": low,
            "short_high": max(prev_highs[-short_len:]),
            "short_low": min(prev_lows[-short_len:]),
            "long_high": max(prev_highs[-long_len:]),
            "long_low": min(prev_lows[-long_len:]),
            "leave_high": max(prev_highs[-leave_len:]),
            "leave_low": min(prev_lows[-leave_len:]),
        }

    def _latch_exit(self) -> bool:
        """Cancel orders and keep closing reduce-only until flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._units = 0
        self._last_entry_price = 0.0
        self._entry_basis = 0.0
        self.cancel_all_orders(self.config.instrument_id)
        if not self.portfolio.is_flat(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _open_unit(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )
        self._units = 1
        self._last_entry_price = price
        self._entry_basis = price

    def _add_unit(self, side: OrderSide, price: float, atr: float) -> None:
        if self._has_pending():
            return
        qty = self._qty(
            price,
            float(self.config.pyramid_leg_fraction) / float(self.config.order_fraction),
        )
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )
        self._units += 1
        self._last_entry_price = price
        mult = float(self.config.pyramid_atr_multiple)
        if side == OrderSide.BUY:
            self._entry_basis = max(self._entry_basis, price - mult * atr)
        else:
            self._entry_basis = min(self._entry_basis, price + mult * atr)

    def _avg_entry(self) -> float | None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _qty(self, price: float, size_multiplier: float = 1.0):
        """Size one opening leg from the Runtime exposure snapshot.

        ``size_multiplier`` is the dimensionless source leg ratio (pyramid legs use
        ``pyramid_leg_fraction / order_fraction``).
        """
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
                strategy_size_multiplier=size_multiplier,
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
                     "strategy_size_multiplier": size_multiplier,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity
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
        self._highs.clear()
        self._lows.clear()
        self._prev_close = None
        self._prev_high = None
        self._prev_low = None
        self._atr = None
        self._tr_window.clear()
        self._last_failure = True
        self._units = 0
        self._last_entry_price = 0.0
        self._entry_basis = 0.0
        self._exit_pending = False
