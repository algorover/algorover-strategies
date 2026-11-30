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


STRATEGY_SLUG = "turtle-l1-l2-atr-pyramid-long"


def rma_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    return (prev * (period - 1) + value) / period


class TurtleL1L2AtrPyramidLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 20
    stop_atr_multiplier: PositiveFloat = 3.0
    pyramid_atr_multiplier: PositiveFloat = 0.5
    l1_long: PositiveInt = 20
    l2_long: PositiveInt = 60
    l1_long_exit: PositiveInt = 10
    l2_long_exit: PositiveInt = 20
    max_pyramid_units: PositiveInt = 5
    pyramid_leg_fraction: PositiveFloat = 0.06
    warmup_days: PositiveInt = 70
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.648


class TurtleL1L2AtrPyramidLong(Strategy):
    """Long-only Turtle L1/L2 breakout with ATR stop and pyramiding.

    FMZ index 3877 (多层级动态趋势跟随系统-Multi-Level-Dynamic-Trend-Following-System.md).
    Executable Pine: L1=20 / L2=60 Donchian highs for entry; 10/20 lows plus 3×ATR stop
    for exit; skip next L1 after winning L1 until L2 breakout; pyramid every 0.5 ATR up
    to 5 units. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. ``order_fraction``
    replaces Pine ATR share sizing.

    Review 2026-08-17: exit channels use prior-bar Donchian lows; fake L1 skip tracks
    ``inBuy`` breakout state; ``win`` set on any profitable exit (not L1-only).

    Managed runtime (Strategy Refactor V3): the first unit is one ``capital_fraction_decision``
    of ``order_fraction`` (legacy ``notional_fraction`` 0.30 of the account balance) and each
    of the at most ``max_pyramid_units - 1`` adds uses the bounded multiplier
    ``pyramid_leg_fraction / order_fraction``, always against the Runtime exposure snapshot.
    Position state advances only after an order is actually submitted, and is cleared when
    the entry never produced a position. The channel/ATR exit cancels orders and closes
    reduce-only through a persistent latch until flat with nothing pending. A long without
    recorded entry state (restart) or without an average price is latch-closed.
    """

    def __init__(self, config: TurtleL1L2AtrPyramidLongConfig) -> None:
        super().__init__(config)
        if config.stop_atr_multiplier < 0.1:
            raise ValueError("stop_atr_multiplier must be >= 0.1")
        if config.pyramid_leg_fraction > config.order_fraction:
            raise ValueError("pyramid_leg_fraction must not exceed order_fraction")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        total = float(config.order_fraction) + float(config.pyramid_leg_fraction) * (
            int(config.max_pyramid_units) - 1
        )
        if total > float(config.max_total_exposure_fraction):
            raise ValueError("first unit + pyramid legs exceed max_total_exposure_fraction")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        max_len = max(
            config.l1_long,
            config.l2_long,
            config.l1_long_exit,
            config.l2_long_exit,
            config.atr_period,
        )
        self._highs: deque[float] = deque(maxlen=max_len)
        self._lows: deque[float] = deque(maxlen=max_len)
        self._prev_close: float | None = None
        self._atr: float | None = None
        self._atr_seed: list[float] = []
        self._win = False
        self._fake = False
        self._mode = ""
        self._buy_price = 0.0
        self._next_buy_price = 0.0
        self._vol_stop_price = 0.0
        self._pyramid_units = 0
        self._in_position = False
        self._fake_buy_price = 0.0
        self._track_in_buy = False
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

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        levels = self._advance(bar, trade=False)
        if self._exit_pending and self._latch_exit():
            return
        if levels is None:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long and (not self._in_position or self._avg_entry() <= 0.0):
            self._latch_exit()  # restart or untracked long: fail closed
            return
        if self._in_position and not is_long and not self._has_pending():
            self._reset_position(win=self._win)  # entry never produced a position

        if self._in_position:
            exit_stop = self._exit_stop(levels)
            if low <= exit_stop:
                profitable = close >= self._avg_entry()
                self._reset_position(win=profitable)
                self._latch_exit()
                return
            if high >= self._next_buy_price and self._pyramid_units < int(
                self.config.max_pyramid_units
            ):
                if not self._has_pending():
                    self._pyramid_buy(close, levels["atr"])
        elif self._track_in_buy:
            exit_stop = self._exit_stop(levels)
            if low <= exit_stop:
                if self._fake:
                    self._win = close >= self._fake_buy_price
                    self._fake = False
                self._track_in_buy = False
                self._vol_stop_price = 0.0

        if self._has_pending():
            return

        l1_prev = levels["l1_long_prev"]
        l2_prev = levels["l2_long_prev"]
        if not self._in_position:
            if not self._track_in_buy and (high > l1_prev or high > l2_prev):
                self._track_in_buy = True
                if high > l1_prev:
                    self._mode = "L1"
                    self._vol_stop_price = close - float(self.config.stop_atr_multiplier) * levels["atr"]
                elif high > l2_prev:
                    self._mode = "L2"
                    self._vol_stop_price = close - float(self.config.stop_atr_multiplier) * levels["atr"]

            if not self._fake and high > l1_prev and not self._win:
                self._enter_long("L1", close, levels["atr"])
            elif high > l2_prev:
                self._fake = False
                self._enter_long("L2", close, levels["atr"])
            elif self._win and high > l1_prev:
                self._fake = True
                self._fake_buy_price = close
                self._mode = "L1"
                self._vol_stop_price = close - float(self.config.stop_atr_multiplier) * levels["atr"]

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_highs = list(self._highs)
        prev_lows = list(self._lows)

        if self._prev_close is not None:
            tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
            period = int(self.config.atr_period)
            if self._atr is None:
                self._atr_seed.append(tr)
                if len(self._atr_seed) >= period:
                    self._atr = sum(self._atr_seed) / period
            else:
                self._atr = rma_next(self._atr, tr, period)
        self._prev_close = close
        self._highs.append(high)
        self._lows.append(low)

        if self._atr is None:
            return None

        l1 = int(self.config.l1_long)
        l2 = int(self.config.l2_long)
        l1_long_prev = max(prev_highs[-l1:]) if len(prev_highs) >= l1 else None
        l2_long_prev = max(prev_highs[-l2:]) if len(prev_highs) >= l2 else None
        if l1_long_prev is None or l2_long_prev is None:
            return None

        l1_exit = int(self.config.l1_long_exit)
        l2_exit = int(self.config.l2_long_exit)
        l1_exit_prev = (
            min(prev_lows[-l1_exit:]) if len(prev_lows) >= l1_exit else None
        )
        l2_exit_prev = (
            min(prev_lows[-l2_exit:]) if len(prev_lows) >= l2_exit else None
        )
        if l1_exit_prev is None or l2_exit_prev is None:
            return None

        return {
            "atr": self._atr,
            "l1_long_prev": l1_long_prev,
            "l2_long_prev": l2_long_prev,
            "l1_exit_prev": l1_exit_prev,
            "l2_exit_prev": l2_exit_prev,
        }

    def _exit_stop(self, levels: dict[str, float]) -> float:
        channel = (
            levels["l1_exit_prev"] if self._mode == "L1" else levels["l2_exit_prev"]
        )
        return max(channel, self._vol_stop_price)

    def _latch_exit(self) -> bool:
        """Cancel orders and keep closing reduce-only until flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._reset_position(win=self._win)
        self.cancel_all_orders(self.config.instrument_id)
        if not self.portfolio.is_flat(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _enter_long(self, mode: str, close: float, atr: float) -> None:
        if not self._submit(OrderSide.BUY, 1.0, close):
            return
        self._mode = mode
        self._in_position = True
        self._track_in_buy = False
        self._buy_price = close
        self._vol_stop_price = close - float(self.config.stop_atr_multiplier) * atr
        self._next_buy_price = close + float(self.config.pyramid_atr_multiplier) * atr
        self._pyramid_units = 1

    def _pyramid_buy(self, close: float, atr: float) -> None:
        multiplier = float(self.config.pyramid_leg_fraction) / float(self.config.order_fraction)
        if not self._submit(OrderSide.BUY, multiplier, close):
            return
        self._vol_stop_price = close - float(self.config.stop_atr_multiplier) * atr
        self._buy_price = close
        self._next_buy_price = close + float(self.config.pyramid_atr_multiplier) * atr
        self._pyramid_units += 1

    def _reset_position(self, *, win: bool) -> None:
        self._in_position = False
        self._mode = ""
        self._buy_price = 0.0
        self._next_buy_price = 0.0
        self._vol_stop_price = 0.0
        self._pyramid_units = 0
        self._win = win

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
        self._win = False
        self._fake = False
        self._mode = ""
        self._buy_price = 0.0
        self._next_buy_price = 0.0
        self._vol_stop_price = 0.0
        self._pyramid_units = 0
        self._in_position = False
        self._fake_buy_price = 0.0
        self._track_in_buy = False
        self._exit_pending = False
