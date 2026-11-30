from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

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

STRATEGY_SLUG = "rsi-ma-reversal"


def linreg(values: list[float]) -> float:
    """Least-squares linear regression endpoint (Pine linreg offset=0)."""
    n = len(values)
    if n == 0:
        return 0.0
    if n == 1:
        return values[0]
    xs = list(range(n))
    x_mean = (n - 1) / 2.0
    y_mean = sum(values) / n
    num = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, values))
    den = sum((x - x_mean) ** 2 for x in xs)
    slope = 0.0 if den == 0 else num / den
    intercept = y_mean - slope * x_mean
    return intercept + slope * (n - 1)


def triangular_ma(values: list[float], period: int) -> float | None:
    if len(values) < period or period < 1:
        return None
    window = values[-period:]
    half = (period + 1) // 2
    first = [sum(window[i - half + 1 : i + 1]) / half for i in range(half - 1, len(window))]
    if len(first) < half:
        return None
    return sum(first[-half:]) / half


class RsiMaReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Smoothed-source RSI versus its triangular MA (MightyZinger SRSI)."""

    instrument_id: InstrumentId
    bar_type: BarType
    source_ma_period: PositiveInt = 50
    rsi_period: PositiveInt = 2
    rsi_ma_period: PositiveInt = 5
    use_heikin_ashi: bool = True
    stop_loss_pct: PositiveFloat = 3.0
    take_profit_pct: PositiveFloat = 5.0
    allow_long: bool = True
    allow_short: bool = False
    warmup_days: PositiveInt = 40
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RsiMaReversal(Strategy):
    """Port of FMZ Reversal Trading Strategy Based on Stochastic RSI.

    Despite the FMZ title, the active Pine is RSI of a linreg-smoothed source
    crossing its triangular MA. Default is long-only with HA source; short
    entry was commented out in the source. Percent SL/TP added.

    2026-08-11: fixed ``RelativeStrengthIndex`` being left at its
    NautilusTrader default (EMA-style smoothing) while Pine's built-in
    ``rsi()`` is always Wilder/RMA-smoothed; now passes
    ``ma_type=MovingAverageType.WILDER`` explicitly.

    Changelog:
    - 2026-09-26: Strategy Refactor V3. The account-balance ``notional_fraction`` is
      replaced by the shared capital-fraction decision against the Runtime exposure
      snapshot. The existing close-based stop/target from the actual average entry and
      the opposite-cross exit now cancel open orders and close reduce-only through a
      persistent latch until flat with nothing pending; a position without a strategy
      position record (restart) is closed through the latch instead of using a zero
      entry price.
    """

    def __init__(self, config: RsiMaReversalConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= float(config.stop_loss_pct) < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.rsi = RelativeStrengthIndex(config.rsi_period, ma_type=MovingAverageType.WILDER)
        need = config.source_ma_period + config.rsi_ma_period + 5
        self._src: deque[float] = deque(maxlen=need)
        self._rsi_hist: deque[float] = deque(maxlen=config.rsi_ma_period + 5)
        self._ha_open: float | None = None
        self._ha_close: float | None = None
        self._prev_rsi: float | None = None
        self._prev_ma: float | None = None
        self._exit_pending = False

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
        crosses = self._crosses(bar)
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        entry = self._average_entry() if in_position else None
        if in_position and entry is None:
            # Restart without a strategy position record: exit, never hold unprotected.
            self._latch_exit(True)
            return
        if crosses is None or self._has_pending():
            return
        cross_up, cross_dn = crosses
        close = bar.close.as_double()
        if in_position:
            sl = float(self.config.stop_loss_pct) / 100.0
            tp = float(self.config.take_profit_pct) / 100.0
            if is_long:
                hit = close <= entry * (1.0 - sl) or close >= entry * (1.0 + tp) or cross_dn
            else:
                hit = close >= entry * (1.0 + sl) or close <= entry * (1.0 - tp) or cross_up
            if hit:
                self._latch_exit(True)
            return
        if self.config.allow_long and cross_up:
            self._enter(OrderSide.BUY, close)
        elif self.config.allow_short and cross_dn:
            self._enter(OrderSide.SELL, close)

    def _crosses(self, bar: Bar) -> tuple[bool, bool] | None:
        """Advance the indicators and return (cross_up, cross_down) when ready."""
        prev_rsi, prev_ma = self._prev_rsi, self._prev_ma
        state = self._update(bar)
        if state is None or prev_rsi is None or prev_ma is None:
            return None
        rsi_v, ma_v = state
        return prev_rsi <= prev_ma and rsi_v > ma_v, prev_rsi >= prev_ma and rsi_v < ma_v

    def _source(self, bar: Bar) -> float:
        o = bar.open.as_double()
        h = bar.high.as_double()
        l = bar.low.as_double()
        c = bar.close.as_double()
        if not self.config.use_heikin_ashi:
            return c
        ha_close = (o + h + l + c) / 4.0
        if self._ha_open is None or self._ha_close is None:
            ha_open = (o + c) / 2.0
        else:
            ha_open = (self._ha_open + self._ha_close) / 2.0
        self._ha_open = ha_open
        self._ha_close = ha_close
        return ha_close

    def _update(self, bar: Bar) -> tuple[float, float] | None:
        src = self._source(bar)
        prior_rsi = self.rsi.value if self.rsi.initialized else None
        prior_ma = triangular_ma(list(self._rsi_hist), self.config.rsi_ma_period)
        self._src.append(src)
        if len(self._src) < self.config.source_ma_period:
            return None
        smoothed = linreg(list(self._src)[-self.config.source_ma_period :])
        self.rsi.update_raw(smoothed)
        if not self.rsi.initialized:
            return None
        self._rsi_hist.append(self.rsi.value)
        ma = triangular_ma(list(self._rsi_hist), self.config.rsi_ma_period)
        if ma is None:
            return None
        if prior_rsi is not None:
            self._prev_rsi = prior_rsi
        if prior_ma is not None:
            self._prev_ma = prior_ma
        return self.rsi.value, ma

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry happens on this path.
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.rsi.reset()
        self._src.clear()
        self._rsi_hist.clear()
        self._ha_open = self._ha_close = None
        self._prev_rsi = self._prev_ma = None
        self._exit_pending = False
