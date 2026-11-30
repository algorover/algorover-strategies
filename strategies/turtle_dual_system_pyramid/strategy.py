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


STRATEGY_SLUG = "turtle-dual-system-pyramid"


def rma_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    return (prev * (period - 1) + value) / period


class TurtleDualSystemPyramidConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 20
    stop_atr_multiplier: PositiveFloat = 1.5
    pyramid_profit_atr: PositiveFloat = 0.5
    s1_long: PositiveInt = 20
    s2_long: PositiveInt = 55
    s1_short: PositiveInt = 15
    s2_short: PositiveInt = 55
    s1_long_exit: PositiveInt = 10
    s2_long_exit: PositiveInt = 20
    s1_short_exit: PositiveInt = 7
    s2_short_exit: PositiveInt = 20
    max_pyramid_legs: PositiveInt = 5
    pyramid_leg_fraction: PositiveFloat = 0.06
    warmup_days: PositiveInt = 70
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.648


class TurtleDualSystemPyramid(Strategy):
    """Dual-system Turtle breakout with skip filter, pyramids, and channel exits.

    FMZ index 3501 (Breakout-Reversal-Model-Based-on-Turtle-Trading-Strategy.md).
    Executable Pine: S1/S2 Donchian buy-stop entries, ATR stop with 10% cap,
    skip after profitable S1 exit, pyramiding every ``pyramid_profit`` ATR, and
    channel/ATR combined ``strategy.exit`` stops. Pine ATR-based unit sizing is
    replaced by ``order_fraction`` / ``pyramid_leg_fraction``. Buy-stop entries
    require same-bar high/low touch. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    Review 2026-08-14: channel exits use prior-bar Donchian (Pine ``[1]``).

    Managed runtime (Strategy Refactor V3): the first unit is one ``capital_fraction_decision``
    of ``order_fraction`` (legacy ``notional_fraction`` 0.30 of the account balance) and each
    of the at most ``max_pyramid_legs - 1`` adds uses the bounded multiplier
    ``pyramid_leg_fraction / order_fraction``, always against the Runtime exposure snapshot.
    A long breakout while short closes the short reduce-only first and opens the long only
    from ``on_position_closed`` once flat with no pending orders; at most one entry is
    submitted per bar. The combined channel/ATR exit cancels orders and closes reduce-only
    through a persistent latch until flat with nothing pending. A position without recorded
    system state (restart) or without an average price is latch-closed.
    """

    def __init__(self, config: TurtleDualSystemPyramidConfig) -> None:
        super().__init__(config)
        if config.stop_atr_multiplier < 0.1:
            raise ValueError("stop_atr_multiplier must be >= 0.1")
        if config.pyramid_leg_fraction > config.order_fraction:
            raise ValueError("pyramid_leg_fraction must not exceed order_fraction")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        total = float(config.order_fraction) + float(config.pyramid_leg_fraction) * (
            int(config.max_pyramid_legs) - 1
        )
        if total > float(config.max_total_exposure_fraction):
            raise ValueError("first unit + pyramid legs exceed max_total_exposure_fraction")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        max_len = max(
            config.s1_long,
            config.s2_long,
            config.s1_short,
            config.s2_short,
            config.s1_long_exit,
            config.s2_long_exit,
            config.s1_short_exit,
            config.s2_short_exit,
            config.atr_period,
        )
        self._highs: deque[float] = deque(maxlen=max_len)
        self._lows: deque[float] = deque(maxlen=max_len)
        self._prev_close: float | None = None
        self._atr: float | None = None
        self._atr_seed: list[float] = []
        self._skip = False
        self._unskip_buffer_long = False
        self._unskip_buffer_short = False
        self._active_system = 0
        self._buy_price_long = 0.0
        self._buy_price_short = 0.0
        self._stop_loss_long = 0.0
        self._stop_loss_short = 0.0
        self._pyramid_legs = 0
        self._exit_pending = False
        self._deferred_long: tuple[int, float, float] | None = None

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
        self._deferred_long = None
        if self._exit_pending and self._latch_exit():
            return
        if levels is None:
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (is_long or is_short) and (self._active_system == 0 or self._avg_entry() <= 0.0):
            self._latch_exit()  # restart or untracked position: fail closed
            return

        if is_long and self._active_system > 0:
            exit_stop = self._long_exit_stop(levels)
            if low <= exit_stop:
                profitable = exit_stop > self._avg_entry() * (1.0 - 0.0018)
                self._reset_position_state(skip=profitable and self._active_system == 1)
                self._latch_exit()
                return
            self._maybe_pyramid_long(close, levels["atr"])
        elif is_short and self._active_system > 0:
            exit_stop = self._short_exit_stop(levels)
            if high >= exit_stop:
                profitable = exit_stop < self._avg_entry() * (1.0 - 0.0018)
                self._reset_position_state(skip=profitable and self._active_system == 1)
                self._latch_exit()
                return
            self._maybe_pyramid_short(close, levels["atr"])

        if is_long or is_short:
            if self._skip:
                self._skip = False
                self._unskip_buffer_long = False
                self._unskip_buffer_short = False

        if self._has_pending():
            return

        entered = False
        if not is_long:
            long_entry = None
            if not self._skip and high >= levels["s1_long"]:
                long_entry = (1, levels["s1_long"], levels["atr"])
            elif self._skip and high >= levels["s2_long"]:
                long_entry = (2, levels["s2_long"], levels["atr"])
            if long_entry is not None and is_short:
                # Close the short first; the long opens only once actually flat.
                self._deferred_long = long_entry
                self._reset_position_state(skip=self._skip)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
            if long_entry is not None:
                system, breakout, atr = long_entry
                entered = self._enter_long(system=system, breakout=breakout, atr=atr)

        if entered:
            return
        if not is_short and not self.portfolio.is_net_long(self.config.instrument_id):
            if not self._skip and low <= levels["s1_short"]:
                self._enter_short(system=1, breakout=levels["s1_short"], atr=levels["atr"])
            elif self._skip and low <= levels["s2_short"]:
                self._enter_short(system=2, breakout=levels["s2_short"], atr=levels["atr"])

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        prev_highs = list(self._highs)
        prev_lows = list(self._lows)
        if self._prev_close is not None:
            true_range = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
            period = int(self.config.atr_period)
            if self._atr is None:
                self._atr_seed.append(true_range)
                if len(self._atr_seed) >= period:
                    self._atr = sum(self._atr_seed) / period
            else:
                self._atr = rma_next(self._atr, true_range, period)
        self._prev_close = close
        self._highs.append(high)
        self._lows.append(low)

        if self._atr is None:
            return None

        s1_long_prev = max(prev_highs[-int(self.config.s1_long) :]) if len(prev_highs) >= int(self.config.s1_long) else None
        s2_long_prev = max(prev_highs[-int(self.config.s2_long) :]) if len(prev_highs) >= int(self.config.s2_long) else None
        s1_short_prev = min(prev_lows[-int(self.config.s1_short) :]) if len(prev_lows) >= int(self.config.s1_short) else None
        s2_short_prev = min(prev_lows[-int(self.config.s2_short) :]) if len(prev_lows) >= int(self.config.s2_short) else None

        if self._skip and s1_long_prev is not None and s2_long_prev is not None:
            if high > s1_long_prev and high < s2_long_prev:
                self._unskip_buffer_long = True
        if self._skip and s1_short_prev is not None and s2_short_prev is not None:
            if low < s1_short_prev and low > s2_short_prev:
                self._unskip_buffer_short = True
        if self._unskip_buffer_long and s1_long_prev is not None and high < s1_long_prev:
            self._skip = False
            self._unskip_buffer_long = False
        if self._unskip_buffer_short and s1_short_prev is not None and low > s1_short_prev:
            self._skip = False
            self._unskip_buffer_short = False

        s1_long = max(list(self._highs)[-int(self.config.s1_long) :])
        s2_long = max(list(self._highs)[-int(self.config.s2_long) :])
        s1_short = min(list(self._lows)[-int(self.config.s1_short) :])
        s2_short = min(list(self._lows)[-int(self.config.s2_short) :])
        exit_long_s1 = (
            min(prev_lows[-int(self.config.s1_long_exit) :])
            if len(prev_lows) >= int(self.config.s1_long_exit)
            else min(list(self._lows)[-int(self.config.s1_long_exit) :])
        )
        exit_long_s2 = (
            min(prev_lows[-int(self.config.s2_long_exit) :])
            if len(prev_lows) >= int(self.config.s2_long_exit)
            else min(list(self._lows)[-int(self.config.s2_long_exit) :])
        )
        exit_short_s1 = (
            max(prev_highs[-int(self.config.s1_short_exit) :])
            if len(prev_highs) >= int(self.config.s1_short_exit)
            else max(list(self._highs)[-int(self.config.s1_short_exit) :])
        )
        exit_short_s2 = (
            max(prev_highs[-int(self.config.s2_short_exit) :])
            if len(prev_highs) >= int(self.config.s2_short_exit)
            else max(list(self._highs)[-int(self.config.s2_short_exit) :])
        )

        return {
            "atr": self._atr,
            "s1_long": s1_long,
            "s2_long": s2_long,
            "s1_short": s1_short,
            "s2_short": s2_short,
            "exit_long_s1": exit_long_s1,
            "exit_long_s2": exit_long_s2,
            "exit_short_s1": exit_short_s1,
            "exit_short_s2": exit_short_s2,
        }

    def _long_exit_stop(self, levels: dict[str, float]) -> float:
        channel = levels["exit_long_s1"] if self._active_system == 1 else levels["exit_long_s2"]
        return max(channel, self._stop_loss_long)

    def _short_exit_stop(self, levels: dict[str, float]) -> float:
        channel = levels["exit_short_s1"] if self._active_system == 1 else levels["exit_short_s2"]
        return min(channel, self._stop_loss_short)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        entry = self._deferred_long
        if entry is None or self._exit_pending:
            return
        if not self.portfolio.is_flat(self.config.instrument_id) or self._has_pending():
            return
        self._deferred_long = None
        system, breakout, atr = entry
        self._enter_long(system=system, breakout=breakout, atr=atr)

    def _latch_exit(self) -> bool:
        """Cancel orders and keep closing reduce-only until flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_long = None
        self._reset_position_state(skip=self._skip)
        self.cancel_all_orders(self.config.instrument_id)
        if not self.portfolio.is_flat(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _leg_multiplier(self) -> float:
        return float(self.config.pyramid_leg_fraction) / float(self.config.order_fraction)

    def _enter_long(self, *, system: int, breakout: float, atr: float) -> bool:
        stop = breakout - float(self.config.stop_atr_multiplier) * atr
        if stop < breakout * 0.9:
            stop = breakout * 0.9
        if not self._submit(OrderSide.BUY, 1.0, breakout):
            return False
        self._active_system = system
        self._buy_price_long = breakout
        self._stop_loss_long = stop
        self._pyramid_legs = 1
        return True

    def _enter_short(self, *, system: int, breakout: float, atr: float) -> bool:
        stop = breakout + float(self.config.stop_atr_multiplier) * atr
        if stop > breakout * 1.1:
            stop = breakout * 1.1
        if not self._submit(OrderSide.SELL, 1.0, breakout):
            return False
        self._active_system = system
        self._buy_price_short = breakout
        self._stop_loss_short = stop
        self._pyramid_legs = 1
        return True

    def _maybe_pyramid_long(self, close: float, atr: float) -> None:
        if self._pyramid_legs >= int(self.config.max_pyramid_legs):
            return
        if close <= self._buy_price_long + float(self.config.pyramid_profit_atr) * atr:
            return
        if self._has_pending():
            return
        if not self._submit(OrderSide.BUY, self._leg_multiplier(), close):
            return
        self._stop_loss_long += float(self.config.pyramid_profit_atr) * atr
        self._buy_price_long = close
        self._pyramid_legs += 1

    def _maybe_pyramid_short(self, close: float, atr: float) -> None:
        if self._pyramid_legs >= int(self.config.max_pyramid_legs):
            return
        if close >= self._buy_price_short - float(self.config.pyramid_profit_atr) * atr:
            return
        if self._has_pending():
            return
        if not self._submit(OrderSide.SELL, self._leg_multiplier(), close):
            return
        self._stop_loss_short -= float(self.config.pyramid_profit_atr) * atr
        self._buy_price_short = close
        self._pyramid_legs += 1

    def _submit(self, side: OrderSide, size_multiplier: float, price: float) -> bool:
        quantity = self._qty(price, size_multiplier)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

    def _reset_position_state(self, *, skip: bool) -> None:
        self._active_system = 0
        self._buy_price_long = 0.0
        self._buy_price_short = 0.0
        self._stop_loss_long = 0.0
        self._stop_loss_short = 0.0
        self._pyramid_legs = 0
        self._skip = skip

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._prev_close = None
        self._atr = None
        self._atr_seed.clear()
        self._skip = False
        self._unskip_buffer_long = False
        self._unskip_buffer_short = False
        self._active_system = 0
        self._buy_price_long = 0.0
        self._buy_price_short = 0.0
        self._stop_loss_long = 0.0
        self._stop_loss_short = 0.0
        self._pyramid_legs = 0
        self._exit_pending = False
        self._deferred_long = None
