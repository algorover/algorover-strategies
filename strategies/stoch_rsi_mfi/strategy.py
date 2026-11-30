from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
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
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def money_flow_index(
    typical: deque[float],
    volumes: deque[float],
    period: int,
) -> float | None:
    """Classic MFI over the last ``period`` completed bars."""
    if len(typical) < period + 1 or len(volumes) < period + 1:
        return None
    pos = neg = 0.0
    typ = list(typical)[-(period + 1) :]
    vol = list(volumes)[-(period + 1) :]
    for i in range(1, len(typ)):
        raw = typ[i] * vol[i]
        if typ[i] > typ[i - 1]:
            pos += raw
        elif typ[i] < typ[i - 1]:
            neg += raw
    if neg <= 0.0:
        return 100.0 if pos > 0.0 else 50.0
    ratio = pos / neg
    return 100.0 - (100.0 / (1.0 + ratio))


STRATEGY_SLUG = "stoch-rsi-mfi"


class StochRsiMfiConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Stoch RSI / MFI oversold-overbought flip strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 11
    stoch_period: PositiveInt = 11
    smooth_k: PositiveInt = 3
    smooth_d: PositiveInt = 3
    mfi_period: PositiveInt = 14
    stoch_oversold: PositiveFloat = 20.0
    stoch_overbought: PositiveFloat = 70.0
    mfi_oversold: PositiveFloat = 20.0
    mfi_overbought: PositiveFloat = 70.0
    stop_loss_pct: PositiveFloat = 2.0
    take_profit_pct: PositiveFloat = 4.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class StochRsiMfi(Strategy):
    """Port of FMZ Stoch RSI + MFI bot.

    Long when StochRSI %K crosses above oversold or MFI crosses above oversold.
    Short when either crosses below its overbought level. Percent SL/TP added
    because the source script had none.

    2026-08-11: fixed two compounding bugs — ``ma_type`` on the RSI
    defaulted to EMA instead of Pine's Wilder-smoothed ``rsi()``, and
    ``_stoch_k`` had a side effect (appending to ``_k_hist``) that was
    triggered twice per bar (once for ``prev_k``, once for ``k``), corrupting
    the %K smoothing window and, combined with reading ``_prev_k``/``_prev_mfi``
    before calling ``_update``, comparing against values from two bars back
    instead of one. The source's highest/lowest RSI window lengths (11/7,
    asymmetric) are both collapsed to ``stoch_period`` here; reverse signals
    close the position rather than flip it same-bar. ``smooth_d`` is kept for
    parameter-table parity only (the source's D line is never used for
    signals either).

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and exposure gate; the percent
    stop is checked from the actual average entry on the completed-bar close with an exit
    latch that cancels open orders and closes reduce-only until flat; exits use the actual position.
    """

    def __init__(self, config: StochRsiMfiConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_bar_type = config.bar_type
        self.rsi = RelativeStrengthIndex(config.rsi_period, ma_type=MovingAverageType.WILDER)
        hist = max(config.stoch_period, config.mfi_period) + config.smooth_k + 5
        self._rsi_hist: deque[float] = deque(maxlen=hist)
        self._k_hist: deque[float] = deque(maxlen=config.smooth_d + 2)
        self._typical: deque[float] = deque(maxlen=config.mfi_period + 5)
        self._volumes: deque[float] = deque(maxlen=config.mfi_period + 5)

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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._signals(bar)
        if self._risk_exit(bar):
            return
        if signals is None or self._has_pending():
            return
        buy, sell = signals
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long or is_short:
            entry = self._average_entry()
            if entry is None:
                return
            tp = float(self.config.take_profit_pct) / 100.0
            if is_long:
                hit = close >= entry * (1.0 + tp) or sell
            else:
                hit = close <= entry * (1.0 - tp) or buy
            if hit:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self.config.allow_long and buy:
            self._enter(OrderSide.BUY, close)
        elif self.config.allow_short and sell:
            self._enter(OrderSide.SELL, close)

    def _signals(self, bar: Bar) -> tuple[bool, bool] | None:
        prev_k = self._current_k()
        prev_mfi = money_flow_index(self._typical, self._volumes, self.config.mfi_period)
        self._update(bar)
        k = self._current_k()
        mfi = money_flow_index(self._typical, self._volumes, self.config.mfi_period)
        if prev_k is None or prev_mfi is None or k is None or mfi is None:
            return None
        buy = (prev_k <= float(self.config.stoch_oversold) < k) or (
            prev_mfi <= float(self.config.mfi_oversold) < mfi
        )
        sell = (prev_k >= float(self.config.stoch_overbought) > k) or (
            prev_mfi >= float(self.config.mfi_overbought) > mfi
        )
        return buy, sell

    def _update(self, bar: Bar) -> None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        vol = bar.volume.as_double()
        self.rsi.update_raw(close)
        if self.rsi.initialized:
            self._rsi_hist.append(self.rsi.value)
            raw = self._raw_stoch()
            if raw is not None:
                self._k_hist.append(raw)
        typical = (high + low + close) / 3.0
        self._typical.append(typical)
        self._volumes.append(max(vol, 0.0))

    def _raw_stoch(self) -> float | None:
        period = self.config.stoch_period
        if len(self._rsi_hist) < period:
            return None
        window = list(self._rsi_hist)[-period:]
        lo, hi = min(window), max(window)
        return 50.0 if hi <= lo else 100.0 * (window[-1] - lo) / (hi - lo)

    def _current_k(self) -> float | None:
        if len(self._k_hist) < self.config.smooth_k:
            return None
        recent = list(self._k_hist)[-self.config.smooth_k :]
        return sum(recent) / len(recent)

    def _is_in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )

    def _risk_exit(self, bar: Bar) -> bool:
        """Run the percent stop and exit latch; True while the exit is still in progress."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(bar.close.as_double(), bar.close.as_double(), is_long=is_long)
        if self._exit_pending or stop_hit:
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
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

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, checked on a completed bar."""
        entry = self._average_entry()
        if entry is None or entry <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self.rsi.reset()
        self._rsi_hist.clear()
        self._k_hist.clear()
        self._typical.clear()
        self._volumes.clear()
