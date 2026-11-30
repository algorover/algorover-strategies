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


class _WmaStream:
    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.period:
            return None
        weights = range(1, self.period + 1)
        return sum(v * w for v, w in zip(self._values, weights, strict=True)) / sum(weights)


class _SmaStream:
    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.period:
            return None
        return sum(self._values) / self.period


def _pine_reg(xs: deque[float], ys: deque[float], length: int) -> float | None:
    if len(xs) < length or len(ys) < length:
        return None
    x_window = list(xs)[-length:]
    y_window = list(ys)[-length:]
    n = length
    x_ = sum(x_window) / n
    y_ = sum(y_window) / n
    if n <= 1:
        return y_window[-1]
    mx_num = sum((x - x_) ** 2 for x in x_window)
    my_num = sum((y - y_) ** 2 for y in y_window)
    mx = (mx_num / (n - 1)) ** 0.5
    my = (my_num / (n - 1)) ** 0.5
    if mx == 0.0 or my == 0.0:
        return y_window[-1]
    cov = sum((x_window[i] - x_) * (y_window[i] - y_) for i in range(n)) / (n - 1)
    corr = cov / (mx * my)
    slope = corr * (my / mx)
    intercept = y_ - slope * x_
    return x_window[-1] * slope + intercept


STRATEGY_SLUG = "sr-reg-channel-cross-pyramid-flip"


class SrRegChannelCrossPyramidFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sr_length: PositiveInt = 8
    sr_signal_length: PositiveInt = 20
    reg_length: PositiveInt = 14
    highest_long: PositiveInt = 150
    highest_short: PositiveInt = 20
    entry_units: PositiveInt = 1
    max_pyramid_legs: PositiveInt = 50
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.000639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0384


class SrRegChannelCrossPyramidFlip(Strategy):
    """SR synthetic MA crosses regressed neuronal channel with pyramiding entries.

    FMZ index 5783 (黄金交叉交易策略-Trend-Trading-Strategy-Based-on-Golden-Cross.md).
    Executable Pine: ``sr = 2*wma(8)-sma(8)``, ``srsignal = 2*wma(20)-sma(20)``, dynamic
    highest/lowest windows, ``f_reg`` on bar_index, long on ``crossover(sr,nin_)``,
    short on ``crossunder(sr,nup_)``. Pine ``pyramiding=50`` with ``strategy.entry(..., 1)``
    mapped to ``entry_units=1`` min-lot legs. Source ``period: 30m`` →
    ``30-MINUTE-LAST-EXTERNAL``. 2026-08-21: ``lowl``/``nin`` when ``sr>=srsignal`` follow
    Pine (no hist swap on that branch).

    Cross-event pyramid bounded by the source ``pyramiding=50`` (``max_pyramid_legs``
    units counted over every order since flat). A same-direction (or flat) signal is an
    opening leg of ``entry_units`` units, each unit ``order_fraction`` of
    ``initial_capital x leverage``, sized by the shared managed capital-fraction decision
    with the Runtime snapshot (filled gross plus reserved opening orders), so
    ``order_fraction x max_pyramid_legs`` must fit the exposure envelope. As in the
    previous port, an opposite-direction signal while positioned trims one leg: it is now
    an explicit reduce-only order for one leg's quantity, capped at the open position, so
    it can never cross into new exposure. Conflicting long and short signals on one bar
    (which previously netted out) submit nothing. The added ``stop_loss_pct`` loss exit
    (not in the source) closes reduce-only when a completed bar's high/low breaches the
    percentage from the actual average entry price, then latches (cancel open orders,
    keep closing, no entry) until flat with nothing pending; a net position without a
    strategy position record is closed the same way.

    Changelog 2026-09-26: Strategy Refactor V3 managed per-leg sizing replacing the
    instrument ``min_quantity`` legs, reduce-only opposite trims, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: SrRegChannelCrossPyramidFlipConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.entry_units > config.max_pyramid_legs:
            raise ValueError("entry_units must not exceed max_pyramid_legs")
        if config.order_fraction * config.max_pyramid_legs > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x max_pyramid_legs exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._wma8 = _WmaStream(int(config.sr_length))
        self._sma8 = _SmaStream(int(config.sr_length))
        self._wma20 = _WmaStream(int(config.sr_signal_length))
        self._sma20 = _SmaStream(int(config.sr_signal_length))
        self._sr_hist: deque[float] = deque(maxlen=int(config.highest_long))
        self._signal_hist: deque[float] = deque(maxlen=int(config.highest_long))
        self._bar_indexes: deque[float] = deque(maxlen=int(config.highest_long) + 5)
        self._up_hist: deque[float] = deque(maxlen=int(config.reg_length) + 2)
        self._low_hist: deque[float] = deque(maxlen=int(config.reg_length) + 2)
        self._nup_hist: deque[float] = deque(maxlen=int(config.reg_length) + 2)
        self._nin_hist: deque[float] = deque(maxlen=int(config.reg_length) + 2)
        self._bar_count = 0
        self._prev_sr: float | None = None
        self._prev_nin: float | None = None
        self._prev_nup: float | None = None
        self._legs = 0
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
        long_sig, short_sig = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            self._legs = 0
        if self._has_pending() or long_sig == short_sig:
            # No signal, or conflicting signals that would net to nothing.
            return
        self._enter(OrderSide.BUY if long_sig else OrderSide.SELL, bar.close.as_double())

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        w8 = self._wma8.update(close)
        s8 = self._sma8.update(close)
        w20 = self._wma20.update(close)
        s20 = self._sma20.update(close)
        long_sig = short_sig = False
        if w8 is None or s8 is None or w20 is None or s20 is None:
            return long_sig, short_sig

        sr = 2.0 * w8 - s8
        srsignal = 2.0 * w20 - s20
        self._sr_hist.append(sr)
        self._signal_hist.append(srsignal)
        self._bar_count += 1
        self._bar_indexes.append(float(self._bar_count))

        hi_long = int(self.config.highest_long)
        hi_short = int(self.config.highest_short)
        if sr > srsignal:
            up = max(list(self._sr_hist)[-hi_long:])
            nup = max(list(self._signal_hist)[-hi_short:])
        else:
            up = max(list(self._signal_hist)[-hi_long:])
            nup = max(list(self._sr_hist)[-hi_short:])

        if sr < srsignal:
            lowl = min(list(self._sr_hist)[-hi_long:])
            nin = min(list(self._signal_hist)[-hi_short:])
        else:
            lowl = min(list(self._sr_hist)[-hi_long:])
            nin = min(list(self._signal_hist)[-hi_short:])

        self._up_hist.append(up)
        self._low_hist.append(lowl)
        self._nup_hist.append(nup)
        self._nin_hist.append(nin)
        reg_len = int(self.config.reg_length)
        nup_ = _pine_reg(self._bar_indexes, self._nup_hist, reg_len)
        nin_ = _pine_reg(self._bar_indexes, self._nin_hist, reg_len)

        if nup_ is not None and nin_ is not None:
            prev_sr = self._prev_sr
            prev_nin = self._prev_nin
            prev_nup = self._prev_nup
            if prev_sr is not None and prev_nin is not None and prev_nup is not None:
                long_sig = prev_sr <= prev_nin and sr > nin_
                short_sig = prev_sr >= prev_nup and sr < nup_
            self._prev_sr = sr
            self._prev_nin = nin_
            self._prev_nup = nup_

        if trade and self.portfolio.is_flat(self.config.instrument_id):
            self._legs = 0
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        assert self.instrument is not None
        units = int(self.config.entry_units)
        if self._legs + units > int(self.config.max_pyramid_legs):
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (side == OrderSide.BUY and is_short) or (side == OrderSide.SELL and is_long):
            qty = self._trim_quantity(price, units)
            reduce_only = True
        else:
            qty = self._qty(price, units)
            reduce_only = False
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
                reduce_only=reduce_only,
            ),
        )
        self._legs += units

    def _trim_quantity(self, price: float, units: int):
        """One leg's quantity at ``price``, capped at the open position (reduce-only)."""
        assert self.instrument is not None
        c = self.config
        multiplier = float(self.instrument.multiplier)
        raw = c.initial_capital * c.leverage * c.order_fraction * units / (price * multiplier)
        position = abs(float(self.portfolio.net_position(c.instrument_id)))
        minimum = float(self.instrument.min_quantity) if self.instrument.min_quantity is not None else 0.0
        target = min(max(raw, minimum), position)
        if target <= 0.0:
            return None
        try:
            qty = self.instrument.make_qty(target, round_down=True)
        except ValueError:
            return None
        return qty if qty.as_double() > 0.0 else None

    def _qty(self, price: float, units: int = 1):
        """Size one opening leg of ``units`` order_fraction units from the Runtime snapshot."""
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
                strategy_size_multiplier=float(units),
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
                     "strategy_size_multiplier": float(units),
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
        self._wma8 = _WmaStream(int(self.config.sr_length))
        self._sma8 = _SmaStream(int(self.config.sr_length))
        self._wma20 = _WmaStream(int(self.config.sr_signal_length))
        self._sma20 = _SmaStream(int(self.config.sr_signal_length))
        self._sr_hist.clear()
        self._signal_hist.clear()
        self._bar_indexes.clear()
        self._up_hist.clear()
        self._low_hist.clear()
        self._nup_hist.clear()
        self._nin_hist.clear()
        self._bar_count = 0
        self._prev_sr = None
        self._prev_nin = None
        self._prev_nup = None
        self._legs = 0
        self._exit_pending = False
