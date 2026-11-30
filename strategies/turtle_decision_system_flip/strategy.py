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


STRATEGY_SLUG = "turtle-decision-system-flip"


def rma_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    return (prev * (period - 1) + value) / period


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class TurtleDecisionSystemFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    use_mode_two: bool = False
    entry_length_mode1: PositiveInt = 20
    exit_length_mode1: PositiveInt = 10
    entry_length_mode2: PositiveInt = 55
    exit_length_mode2: PositiveInt = 20
    atr_period: PositiveInt = 14
    initial_stop_atr_multiple: PositiveFloat = 2.0
    pyramid_atr_multiple: PositiveFloat = 0.5
    max_units: PositiveInt = 4
    pyramid_leg_fraction: PositiveFloat = 0.06
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.576


class TurtleDecisionSystemFlip(Strategy):
    """Dual-mode Turtle decision system with ATR pyramiding and trailing stops.

    FMZ index 4852 (海龟交易决策系统Turtle-Trading-Decision-System.md). Mode 1 uses
    20/10 Donchian entry/exit with a skip filter after a winning trade; Mode 2 uses
    55/20 channels without the filter. Entries fire on close crossing prior-bar channel
    levels; exits on channel crossunders plus refreshed 2×ATR trailing stops after each
    pyramid add.     Pine ATR share sizing replaced by ``order_fraction`` /
    ``pyramid_leg_fraction``. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Review 2026-08-20: Mode 1 skip resets ``last_trade_win`` when a breakout
    fires but the post-win filter blocks entry; initial stop uses inclusive
    Donchian (``ta.highest/lowest`` on current bar) minus/plus 2×ATR, not close.

    Managed runtime (Strategy Refactor V3): the first unit is one ``capital_fraction_decision``
    of ``order_fraction`` (legacy ``notional_fraction`` 0.30 of the account balance) and each
    of the at most ``max_units - 1`` adds uses the bounded multiplier
    ``pyramid_leg_fraction / order_fraction``, always against the Runtime exposure snapshot.
    Entries happen only when flat. Trailing-stop and channel exits cancel orders and close
    reduce-only through a persistent latch until flat with nothing pending. After a restart
    the trailing stop is rebuilt from the actual average fill minus/plus
    ``initial_stop_atr_multiple`` ATR with no further adds; a position without an average
    price, or already beyond the rebuilt stop, is latch-closed.
    """

    def __init__(self, config: TurtleDecisionSystemFlipConfig) -> None:
        super().__init__(config)
        if config.initial_stop_atr_multiple < 0.1:
            raise ValueError("initial_stop_atr_multiple must be >= 0.1")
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
            config.entry_length_mode1,
            config.exit_length_mode1,
            config.entry_length_mode2,
            config.exit_length_mode2,
            config.atr_period,
        )
        self._highs: deque[float] = deque(maxlen=max_len)
        self._lows: deque[float] = deque(maxlen=max_len)
        self._prev_close: float | None = None
        self._atr: float | None = None
        self._atr_seed: list[float] = []
        self._last_trade_win = False
        self._units = 0
        self._trailing_stop_long: float | None = None
        self._trailing_stop_short: float | None = None
        self._add_unit_price_long: float | None = None
        self._add_unit_price_short: float | None = None
        self._real_entry_price_long: float | None = None
        self._real_entry_price_short: float | None = None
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
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (is_long or is_short) and self._units == 0 and self._restore_stop(
            is_long, close, levels["atr"]
        ):
            return

        if is_long:
            if self._trailing_stop_long is not None and _crossed_under(
                prev_close,
                self._trailing_stop_long,
                close,
                self._trailing_stop_long,
            ):
                self._close_all_long(won=close > self._avg_entry())
                return
            if _crossed_under(prev_close, levels["exit_long"], close, levels["exit_long"]):
                self._close_all_long(won=close > self._avg_entry())
                return
            self._maybe_pyramid_long(close, levels["atr"])
        elif is_short:
            if self._trailing_stop_short is not None and _crossed_over(
                prev_close,
                self._trailing_stop_short,
                close,
                self._trailing_stop_short,
            ):
                self._close_all_short(won=close < self._avg_entry())
                return
            if _crossed_over(prev_close, levels["exit_short"], close, levels["exit_short"]):
                self._close_all_short(won=close < self._avg_entry())
                return
            self._maybe_pyramid_short(close, levels["atr"])

        if self._has_pending() or is_long or is_short:
            return

        long_signal = _crossed_over(
            prev_close,
            levels["entry_long"],
            close,
            levels["entry_long"],
        )
        short_signal = _crossed_under(
            prev_close,
            levels["entry_short"],
            close,
            levels["entry_short"],
        )
        if not long_signal and not short_signal:
            return

        mode_ok = True if self.config.use_mode_two else not self._last_trade_win
        if not mode_ok:
            self._last_trade_win = False
            return

        atr_mult = float(self.config.initial_stop_atr_multiple)
        if long_signal:
            stop = levels["entry_long_inc"] - atr_mult * levels["atr"]
            self._open_long(close, levels["atr"], stop)
        else:
            stop = levels["entry_short_inc"] + atr_mult * levels["atr"]
            self._open_short(close, levels["atr"], stop)

    def _advance(self, bar: Bar, *, trade: bool):
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_highs = list(self._highs)
        prev_lows = list(self._lows)
        prev_close = self._prev_close if self._prev_close is not None else close
        if self._prev_close is not None:
            true_range = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
            period = int(self.config.atr_period)
            if self._atr is None:
                self._atr_seed.append(true_range)
                if len(self._atr_seed) >= period:
                    self._atr = sum(self._atr_seed) / period
            else:
                self._atr = rma_next(self._atr, true_range, period)
        self._highs.append(high)
        self._lows.append(low)
        self._prev_close = close
        if self._atr is None:
            return None

        if self.config.use_mode_two:
            entry_len = int(self.config.entry_length_mode2)
            exit_len = int(self.config.exit_length_mode2)
        else:
            entry_len = int(self.config.entry_length_mode1)
            exit_len = int(self.config.exit_length_mode1)

        if len(prev_highs) < entry_len or len(prev_lows) < max(entry_len, exit_len):
            return None

        entry_long = max(prev_highs[-entry_len:])
        entry_short = min(prev_lows[-entry_len:])
        exit_long = min(prev_lows[-exit_len:])
        exit_short = max(prev_highs[-exit_len:])
        highs_inc = list(self._highs)
        lows_inc = list(self._lows)
        entry_long_inc = max(highs_inc[-entry_len:])
        entry_short_inc = min(lows_inc[-entry_len:])

        return {
            "prev_close": prev_close,
            "atr": self._atr,
            "entry_long": entry_long,
            "entry_short": entry_short,
            "entry_long_inc": entry_long_inc,
            "entry_short_inc": entry_short_inc,
            "exit_long": exit_long,
            "exit_short": exit_short,
        }

    def _restore_stop(self, is_long: bool, close: float, atr: float) -> bool:
        """Rebuild the stop of a restarted position; returns True when it was latch-closed."""
        avg = self._avg_entry()
        if avg <= 0.0:
            self._latch_exit()  # untracked position: fail closed
            return True
        self._units = int(self.config.max_units)  # unit count unknown: no adds
        distance = float(self.config.initial_stop_atr_multiple) * atr
        if is_long:
            stop = avg - distance
            if close <= stop:
                self._latch_exit()
                return True
            self._trailing_stop_long = stop
        else:
            stop = avg + distance
            if close >= stop:
                self._latch_exit()
                return True
            self._trailing_stop_short = stop
        return False

    def _open_long(self, close: float, atr: float, stop: float) -> None:
        if not self._submit(OrderSide.BUY, 1.0, close):
            return
        self._units = 1
        self._real_entry_price_long = close
        self._add_unit_price_long = close + float(self.config.pyramid_atr_multiple) * atr
        self._trailing_stop_long = stop

    def _open_short(self, close: float, atr: float, stop: float) -> None:
        if not self._submit(OrderSide.SELL, 1.0, close):
            return
        self._units = 1
        self._real_entry_price_short = close
        self._add_unit_price_short = close - float(self.config.pyramid_atr_multiple) * atr
        self._trailing_stop_short = stop

    def _leg_multiplier(self) -> float:
        return float(self.config.pyramid_leg_fraction) / float(self.config.order_fraction)

    def _maybe_pyramid_long(self, close: float, atr: float) -> None:
        if (
            self._units >= int(self.config.max_units)
            or self._add_unit_price_long is None
            or close <= self._add_unit_price_long
            or self._has_pending()
        ):
            return
        if not self._submit(OrderSide.BUY, self._leg_multiplier(), close):
            return
        self._real_entry_price_long = close
        self._add_unit_price_long = close + float(self.config.pyramid_atr_multiple) * atr
        self._trailing_stop_long = close - float(self.config.initial_stop_atr_multiple) * atr
        self._units += 1

    def _maybe_pyramid_short(self, close: float, atr: float) -> None:
        if (
            self._units >= int(self.config.max_units)
            or self._add_unit_price_short is None
            or close >= self._add_unit_price_short
            or self._has_pending()
        ):
            return
        if not self._submit(OrderSide.SELL, self._leg_multiplier(), close):
            return
        self._real_entry_price_short = close
        self._add_unit_price_short = close - float(self.config.pyramid_atr_multiple) * atr
        self._trailing_stop_short = close + float(self.config.initial_stop_atr_multiple) * atr
        self._units += 1

    def _close_all_long(self, *, won: bool) -> None:
        self._last_trade_win = won
        self._latch_exit()

    def _close_all_short(self, *, won: bool) -> None:
        self._last_trade_win = won
        self._latch_exit()

    def _latch_exit(self) -> bool:
        """Cancel orders and keep closing reduce-only until flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._reset_position_state()
        self.cancel_all_orders(self.config.instrument_id)
        if not self.portfolio.is_flat(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _reset_position_state(self) -> None:
        self._units = 0
        self._trailing_stop_long = None
        self._trailing_stop_short = None
        self._add_unit_price_long = None
        self._add_unit_price_short = None
        self._real_entry_price_long = None
        self._real_entry_price_short = None

    def _submit(self, side: OrderSide, size_multiplier: float, price: float) -> bool:
        qty = self._qty(price, size_multiplier)
        if qty is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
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
        self._last_trade_win = False
        self._units = 0
        self._trailing_stop_long = None
        self._trailing_stop_short = None
        self._add_unit_price_long = None
        self._add_unit_price_short = None
        self._real_entry_price_long = None
        self._real_entry_price_short = None
        self._exit_pending = False
