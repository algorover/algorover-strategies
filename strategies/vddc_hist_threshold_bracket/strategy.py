from __future__ import annotations

from collections import deque
from datetime import timedelta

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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "vddc-hist-threshold-bracket"


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def pine_stdev(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    mean = sum(window) / length
    var = sum((x - mean) ** 2 for x in window) / length
    return var ** 0.5


def percent_b(value: float, basis: float, dev: float) -> float:
    upper = basis + dev
    lower = basis - dev
    width = upper - lower
    if width <= 0.0:
        return 0.5
    return (value - lower) / width


class VddcHistThresholdBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    nresult_ema_length: PositiveInt = 20
    volume_bb_length: PositiveInt = 20
    volume_bb_mult: PositiveFloat = 2.0
    price_bb_length: PositiveInt = 20
    price_bb_mult: PositiveFloat = 2.0
    hist_smooth: PositiveInt = 2
    oversold: float = -0.1
    overbought: float = 0.4
    long_stop_loss_pct: PositiveFloat = 2.0
    long_take_profit_pct: PositiveFloat = 4.0
    short_stop_loss_pct: PositiveFloat = 2.0
    short_take_profit_pct: PositiveFloat = 4.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class VddcHistThresholdBracket(Strategy):
    """Volume-delta vs price %B histogram threshold entries with percent brackets.

    FMZ index 3409 (基于成交量变化率的多空交替周期震荡器策略Volume-Difference-Delta-Cycle-Oscillator-Trading-Strategy.md).
    ``hist`` is triple-EMA of price %B minus volume-momentum %B. Long when ``hist < oversold``;
    short when ``hist > overbought``; opposite threshold closes open side. Brackets refresh
    from average entry each bar. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A flip closes the open
    position reduce-only first and opens only in ``on_position_closed`` once flat with
    no pending orders. The percent stop/take-profit brackets are recomputed from the
    actual average fill (``avg_px_open``) on every completed bar (restart-safe); a hit
    cancels open orders and closes reduce-only, latched until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing (replaces percent-of-balance
    ``notional_fraction``), close-then-open flip, bracket exit latch.
    """

    def __init__(self, config: VddcHistThresholdBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        for pct in (config.long_stop_loss_pct, config.short_stop_loss_pct):
            if not 0.1 <= pct < 100.0:
                raise ValueError("stop-loss percentages must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        vol_len = int(config.volume_bb_length)
        price_len = int(config.price_bb_length)
        self._nresult_values: deque[float] = deque(maxlen=vol_len + 5)
        self._closes: deque[float] = deque(maxlen=price_len + 5)
        self._nresult_ema: float | None = None
        self._vol_basis_ema: float | None = None
        self._hist_e1: float | None = None
        self._hist_e2: float | None = None
        self._hist_e3: float | None = None
        self._obv = 0.0
        self._pvt = 0.0
        self._prev_close: float | None = None
        self._prev_obv_pvt: float | None = None
        self._hist_min = 1e10
        self._hist_max = -1e10
        self._hist: float | None = None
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
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        bracket_hit = in_position and not self._exit_pending and self._bracket_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or bracket_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending() or signals is None:
            return
        long_sig, short_sig = signals
        close = bar.close.as_double()

        if is_long and short_sig:
            # Opposite threshold closes the long; the short opens only once flat.
            self._deferred_entry = (OrderSide.SELL, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if is_short and long_sig:
            self._deferred_entry = (OrderSide.BUY, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if long_sig and not in_position:
            self._enter(OrderSide.BUY, close)
        elif short_sig and not in_position:
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        prev_close = self._prev_close
        change = 0.0 if prev_close is None else close - prev_close
        if change > 0.0:
            self._obv += volume
        elif change < 0.0:
            self._obv -= volume
        if prev_close is not None and prev_close != 0.0:
            self._pvt += (change / prev_close) * volume

        obv_pvt = self._obv - self._pvt
        result = 0.0 if self._prev_obv_pvt is None else obv_pvt - self._prev_obv_pvt
        self._prev_obv_pvt = obv_pvt
        self._prev_close = close

        self._hist_min = min(self._hist_min, result)
        self._hist_max = max(self._hist_max, result)
        span = max(self._hist_max - self._hist_min, 1e-10)
        normalized = -1.0 + 2.0 * (result - self._hist_min) / span

        self._nresult_ema = ema_next(
            self._nresult_ema,
            normalized,
            int(self.config.nresult_ema_length),
        )
        if self._nresult_ema is None:
            return None

        nresult = self._nresult_ema
        self._nresult_values.append(nresult)
        vol_len = int(self.config.volume_bb_length)
        vol_dev = pine_stdev(self._nresult_values, vol_len)
        if vol_dev is None:
            return None
        self._vol_basis_ema = ema_next(self._vol_basis_ema, nresult, vol_len)
        vol_basis = self._vol_basis_ema
        bbr = percent_b(nresult, vol_basis, float(self.config.volume_bb_mult) * vol_dev)

        self._closes.append(close)
        price_len = int(self.config.price_bb_length)
        if len(self._closes) < price_len:
            return None
        window = list(self._closes)[-price_len:]
        basis1 = sum(window) / price_len
        price_dev = pine_stdev(self._closes, price_len)
        if price_dev is None:
            return None
        bbr1 = percent_b(close, basis1, float(self.config.price_bb_mult) * price_dev)

        diff = bbr1 - bbr
        smooth = int(self.config.hist_smooth)
        self._hist_e1 = ema_next(self._hist_e1, diff, smooth)
        self._hist_e2 = ema_next(self._hist_e2, self._hist_e1, smooth) if self._hist_e1 is not None else None
        self._hist_e3 = (
            ema_next(self._hist_e3, self._hist_e2, smooth) if self._hist_e2 is not None else None
        )
        self._hist = self._hist_e3
        if self._hist is None:
            return None

        if not trade:
            return None
        long_sig = self._hist < float(self.config.oversold)
        short_sig = self._hist > float(self.config.overbought)
        return long_sig, short_sig

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop/take-profit from the actual average fill; restart-safe (no local state)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        avg = float(positions[0].avg_px_open)
        if avg <= 0.0:
            return True
        c = self.config
        if is_long:
            sl, tp = float(c.long_stop_loss_pct), float(c.long_take_profit_pct)
            return low * 100.0 <= avg * (100.0 - sl) or high * 100.0 >= avg * (100.0 + tp)
        sl, tp = float(c.short_stop_loss_pct), float(c.short_take_profit_pct)
        return high * 100.0 >= avg * (100.0 + sl) or low * 100.0 <= avg * (100.0 - tp)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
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
        self._nresult_values.clear()
        self._closes.clear()
        self._nresult_ema = None
        self._vol_basis_ema = None
        self._hist_e1 = self._hist_e2 = self._hist_e3 = None
        self._obv = self._pvt = 0.0
        self._prev_close = None
        self._prev_obv_pvt = None
        self._hist_min = 1e10
        self._hist_max = -1e10
        self._hist = None
        self._exit_pending = False
        self._deferred_entry = None
