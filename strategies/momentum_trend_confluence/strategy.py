from __future__ import annotations

from datetime import timedelta
from math import cos
from math import floor
from math import sin

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "momentum-trend-confluence"
MIN_STOP_LOSS_PCT = 0.1


class MomentumTrendConfluenceConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ Confluence strategy port."""

    instrument_id: InstrumentId
    bar_type: BarType
    harmonic: PositiveInt = 10
    buy_band: float = 9.0
    sell_band: float = -9.0
    reverse: bool = False
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.01860175
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0224


def _pine_round(value: float) -> int:
    """Round a positive Pine period using half-up semantics."""

    return floor(value + 0.5)


def _sma(values: list[float | None], period: int) -> float | None:
    """Return the current simple average, or None before a full valid window."""

    if period <= 0 or len(values) < period:
        return None
    window = values[-period:]
    if any(value is None for value in window):
        return None
    return sum(value for value in window if value is not None) / period


def _lag(values: list[float | None], offset: int) -> float | None:
    """Return a Pine-style historical value from an aligned series."""

    index = len(values) - 1 - offset
    return values[index] if index >= 0 else None


def _state_number(value: float, previous: float, signal: float) -> int:
    """Map value direction and signal position to the original -3..3 state."""

    if value > 0.0 and value < previous and value < signal:
        return 1
    if value > 0.0 and value < previous and value > signal:
        return 2
    if value > 0.0 and value > previous and value < signal:
        return 2
    if value > 0.0 and value > previous and value > signal:
        return 3
    if value < 0.0 and value > previous and value > signal:
        return -1
    if value < 0.0 and value < previous and value > signal:
        return -2
    if value < 0.0 and value > previous and value < signal:
        return -2
    if value < 0.0 and value < previous and value < signal:
        return -3
    return 0


class _ConfluenceSignal:
    """Calculate the Pine series and return the persistent position state."""

    def __init__(self, harmonic: int, buy_band: float, sell_band: float, reverse: bool) -> None:
        if harmonic < 2:
            raise ValueError("harmonic must be at least 2")
        if sell_band >= 0.0 or buy_band <= 0.0:
            raise ValueError("sell_band must be negative and buy_band must be positive")
        self.harmonic = harmonic
        self.buy_band = buy_band
        self.sell_band = sell_band
        self.reverse = reverse
        self.stl = _pine_round((harmonic * 2) - 1 - 0.5)
        self.itl = _pine_round((self.stl * 2) - 1 - 0.5)
        self.ltl = _pine_round((self.itl * 2) - 1 - 0.5)
        self.hoff = _pine_round(harmonic / 2 - 0.5)
        self.soff = _pine_round(self.stl / 2 - 0.5)
        self.ioff = _pine_round(self.itl / 2 - 0.5)
        self._position = 0
        self._series: dict[str, list[float | None]] = {
            name: []
            for name in (
                "close",
                "ohlc4",
                "xh",
                "xs",
                "xi",
                "xl",
                "xh2",
                "xs2",
                "xi2",
                "xl2",
                "xl_ohlc",
                "xv5",
                "xv6",
                "xv7",
                "xv13",
                "xmomsig",
                "xmom",
                "xsum",
                "xerrsum",
                "xvalue70",
            )
        }

    def update(self, open_: float, high: float, low: float, close: float) -> int:
        """Consume one completed bar and return -1, 0, or 1."""

        s = self._series
        s["close"].append(close)
        s["ohlc4"].append((open_ + high + low + close) / 4.0)
        for name, period in (
            ("xh", self.harmonic),
            ("xs", self.stl),
            ("xi", self.itl),
            ("xl", self.ltl),
            ("xh2", self.harmonic - 1),
            ("xs2", self.stl - 1),
            ("xi2", self.itl - 1),
            ("xl2", self.ltl - 1),
        ):
            s[name].append(_sma(s["close"], period))
        s["xl_ohlc"].append(_sma(s["ohlc4"], self.ltl - 1))

        xh = s["xh"][-1]
        xs = s["xs"][-1]
        xi = s["xi"][-1]
        xl = s["xl"][-1]
        xh_prev = _lag(s["xh"], 1)
        xs_prev = _lag(s["xs"], 1)
        xi_prev = _lag(s["xi"], 1)
        xl_prev = _lag(s["xl"], 1)

        def projected(
            average: float | None,
            previous: float | None,
            shorter: float | None,
            period: int,
        ) -> float | None:
            if average is None or previous is None or shorter is None:
                return None
            derivative = average * 2.0 - previous
            return (shorter * (period - 1) + period * derivative - shorter * (period - 1)) / period

        xv5 = projected(xh, xh_prev, s["xh2"][-1], self.harmonic)
        xv6 = projected(xs, xs_prev, s["xs2"][-1], self.stl)
        xv7 = projected(xi, xi_prev, s["xi2"][-1], self.itl)
        xv13 = None
        if xl is not None and xl_prev is not None and s["xl2"][-1] is not None and s["xl_ohlc"][-1] is not None:
            derivative_l = xl * 2.0 - xl_prev
            drl = self.ltl * derivative_l - s["xl2"][-1] * (self.ltl - 1)
            xv13 = (s["xl_ohlc"][-1] * (self.ltl - 1) + drl) / self.ltl
        s["xv5"].append(xv5)
        s["xv6"].append(xv6)
        s["xv7"].append(xv7)
        s["xv13"].append(xv13)

        xvalue2 = self._difference(xs, _lag(s["xh"], self.hoff))
        xvalue3 = self._difference(xi, _lag(s["xs"], self.soff))
        xvalue12 = self._difference(xl, _lag(s["xi"], self.ioff))
        xmomsig = self._sum_three(xvalue2, xvalue3, xvalue12)
        s["xmomsig"].append(xmomsig)
        value9 = self._difference(xv6, _lag(s["xv5"], self.hoff))
        value10 = self._difference(xv7, _lag(s["xv6"], self.soff))
        value14 = self._difference(xv13, _lag(s["xv7"], self.ioff))
        xmom = self._sum_three(value9, value10, value14)
        s["xmom"].append(xmom)

        xsum = self._trig_sum(xv5, xv6, xv7)
        xerr = self._trig_sum(xh, xs, xi)
        s["xsum"].append(xsum)
        xerrsum = None
        old_xsum = _lag(s["xsum"], self.soff)
        old_xh = _lag(s["xh"], self.soff)
        if xsum is not None and xerr is not None and old_xsum is not None and xh is not None and old_xh is not None:
            condition2 = (xsum > old_xsum and xh < old_xh) or (xsum < old_xsum and xh > old_xh)
            xerrsum = (xsum - xerr) * (-1.0 if condition2 else 1.0)
        s["xerrsum"].append(xerrsum)

        xvalue70 = self._difference(xv5, xv13)
        s["xvalue70"].append(xvalue70)
        xerrsig = _sma(s["xerrsum"], self.soff)
        xvalue71 = _sma(s["xvalue70"], self.harmonic)
        previous_err = _lag(s["xerrsum"], 1)
        previous_mom = _lag(s["xmom"], 1)
        previous_value70 = _lag(s["xvalue70"], 1)
        if any(
            value is None
            for value in (
                xerrsum,
                previous_err,
                xerrsig,
                xmom,
                previous_mom,
                xmomsig,
                xvalue70,
                previous_value70,
                xvalue71,
            )
        ):
            return self._position

        err_num = _state_number(xerrsum, previous_err, xerrsig)
        mom_num = _state_number(xmom, previous_mom, xmomsig)
        trend_num = _state_number(xvalue70, previous_value70, xvalue71)
        value42 = err_num + mom_num + trend_num
        if value42 > 0 and xvalue70 > 0:
            confluence = float(value42)
        elif value42 < 0 and xvalue70 < 0:
            confluence = float(value42)
        elif (value42 > 0 and xvalue70 < 0) or (value42 < 0 and xvalue70 > 0):
            confluence = value42 / 10.0
        else:
            confluence = 0.0

        res1 = confluence if confluence >= 1.0 else 0.0
        res2 = confluence if confluence <= -1.0 else 0.0
        res3 = 10.0 * confluence if -1.0 < confluence < 1.0 and confluence != 0.0 else 0.0
        if res2 >= self.sell_band and res2 != 0.0:
            self._position = -1
        elif res1 <= self.buy_band and res1 != 0.0:
            self._position = 1
        elif res3 != 0.0:
            self._position = 0
        return -self._position if self.reverse else self._position

    @staticmethod
    def _difference(left: float | None, right: float | None) -> float | None:
        return left - right if left is not None and right is not None else None

    @staticmethod
    def _sum_three(first: float | None, second: float | None, third: float | None) -> float | None:
        if first is None or second is None or third is None:
            return None
        return first + second + third

    @staticmethod
    def _trig_sum(first: float | None, second: float | None, third: float | None) -> float | None:
        if first is None or second is None or third is None:
            return None
        values = (first, second, third)
        return sum(sin(value * 2.0 * 3.14 / 360.0) + cos(value * 2.0 * 3.14 / 360.0) for value in values)


class MomentumTrendConfluence(Strategy):
    """Bar-close port of the FMZ Pine Confluence position state machine.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. A reversal closes the open
    position reduce-only first and opens the new side only after
    ``on_position_closed`` proves the account flat with no pending orders; a flat
    target closes the position (source behaviour). The source defines no loss exit;
    a percent stop from the actual average entry (``stop_loss_pct``) is checked on
    completed bars and latches until actually flat.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, percent stop and exit latch.
    """

    def __init__(self, config: MomentumTrendConfluenceConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not MIN_STOP_LOSS_PCT <= float(config.stop_loss_pct) < 100.0:
            raise ValueError(f"stop_loss_pct must be in [{MIN_STOP_LOSS_PCT}, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signal = _ConfluenceSignal(
            harmonic=config.harmonic,
            buy_band=config.buy_band,
            sell_band=config.sell_band,
            reverse=config.reverse,
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        target = self._advance(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return
        if target == 0:
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        close = bar.close.as_double()
        if target == 1 and not is_long:
            self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif target == -1 and not is_short:
            self._stage(OrderSide.SELL, close, opposite_open=is_long)

    def _advance(self, bar: Bar) -> int:
        return self._signal.update(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def _stop_hit(self, high: float, low: float, is_long: bool) -> bool:
        """Percent stop from the actual average entry, scaled by 100 for exact boundaries."""
        avg = self._avg_entry()
        if avg <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= avg * (100.0 - pct)
        return high * 100.0 >= avg * (100.0 + pct)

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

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
        self._signal = _ConfluenceSignal(
            harmonic=self.config.harmonic,
            buy_band=self.config.buy_band,
            sell_band=self.config.sell_band,
            reverse=self.config.reverse,
        )
        self._exit_pending = False
        self._deferred_entry = None
