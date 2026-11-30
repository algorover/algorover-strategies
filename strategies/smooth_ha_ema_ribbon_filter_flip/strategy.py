from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _crossed(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return (prev_a <= prev_b and a > b) or (prev_a >= prev_b and a < b)


class _HaState:
    def __init__(self) -> None:
        self.open: float | None = None
        self.prev_close: float | None = None

    def update(self, o: float, h: float, l: float, c: float) -> tuple[float, float, float, float]:
        ha_close = (o + h + l + c) / 4.0
        if self.open is None:
            ha_open = (o + c) / 2.0
        else:
            prev_close = self.prev_close if self.prev_close is not None else ha_close
            ha_open = (self.open + prev_close) / 2.0
        ha_high = max(h, ha_open, ha_close)
        ha_low = min(l, ha_open, ha_close)
        self.open = ha_open
        self.prev_close = ha_close
        return ha_open, ha_high, ha_low, ha_close


class _TripleEma:
    def __init__(self, period: int) -> None:
        self._e1 = ExponentialMovingAverage(period)
        self._e2 = ExponentialMovingAverage(period)
        self._e3 = ExponentialMovingAverage(period)

    def update(self, value: float) -> float | None:
        self._e1.update_raw(value)
        if not self._e1.initialized:
            return None
        self._e2.update_raw(float(self._e1.value))
        if not self._e2.initialized:
            return None
        self._e3.update_raw(float(self._e2.value))
        if not self._e3.initialized:
            return None
        return float(self._e3.value)


STRATEGY_SLUG = "smooth-ha-ema-ribbon-filter-flip"


class SmoothHaEmaRibbonFilterFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ribbon_length: PositiveInt = 11
    ribbon_smoothings: PositiveInt = 3
    use_ha_source: bool = True
    use_ma_filter: bool = True
    filter_length: PositiveInt = 100
    use_rising_falling_filter: bool = True
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SmoothHaEmaRibbonFilterFlip(Strategy):
    """Triple-smoothed EMA Heikin-Ashi ribbon cross with SMA trend filter.

    FMZ index 4536 (平滑移动平均带策略The-Smooth-Moving-Average-Ribbon-Strategy.md).
    Ports the default EMA ribbon (length 11, three smoothings) on HA-smoothed OHLC,
    second HA pass, crossover entries with SMA-100 rising/falling filter, and
    ``close_all`` on any ribbon cross. Exotic MA kernels from source omitted.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Managed runtime (Strategy Refactor V3): opening orders go only through the shared
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). Any ribbon cross closes the open position
    reduce-only; a filtered opposite-direction entry is deferred until
    ``on_position_closed`` proves the account flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry price, then latches until
    flat with nothing pending.
    """

    def __init__(self, config: SmoothHaEmaRibbonFilterFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        period = int(config.ribbon_length)
        self._ribbon_open = _TripleEma(period)
        self._ribbon_high = _TripleEma(period)
        self._ribbon_low = _TripleEma(period)
        self._ribbon_close = _TripleEma(period)
        self._source_ha = _HaState()
        self._ribbon_ha = _HaState()
        self._filter_ma = SimpleMovingAverage(int(config.filter_length))
        self._prev_filter: float | None = None
        self._prev_ribbon_open: float | None = None
        self._prev_ribbon_close: float | None = None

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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signals = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        long_sig, short_sig, close_all = signals
        close = bar.close.as_double()
        side = None
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not long_sig and not is_short:
            side = OrderSide.SELL
        if in_position and (close_all or side is not None):
            # Source close_all on any cross: close reduce-only first and open the
            # filtered new side only once actually flat.
            if side is not None:
                self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if side is not None:
            self._enter(side, close)

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, bool] | None:
        o = bar.open.as_double()
        h = bar.high.as_double()
        l = bar.low.as_double()
        c = bar.close.as_double()
        if self.config.use_ha_source:
            so, sh, sl, sc = self._source_ha.update(o, h, l, c)
        else:
            so, sh, sl, sc = o, h, l, c
        ro = self._ribbon_open.update(so)
        rh = self._ribbon_high.update(sh)
        rl = self._ribbon_low.update(sl)
        rc = self._ribbon_close.update(sc)
        if ro is None or rh is None or rl is None or rc is None:
            return None
        r_ha_o, r_ha_h, r_ha_l, r_ha_c = self._ribbon_ha.update(ro, rh, rl, rc)
        ribbon_open = r_ha_o
        ribbon_close = r_ha_c
        self._filter_ma.update_raw(c)
        if not self._filter_ma.initialized:
            return None
        filter_val = float(self._filter_ma.value)
        if self._prev_ribbon_open is None or self._prev_ribbon_close is None:
            self._prev_ribbon_open = ribbon_open
            self._prev_ribbon_close = ribbon_close
            self._prev_filter = filter_val
            return None

        long_cross = _crossed_over(
            self._prev_ribbon_close,
            self._prev_ribbon_open,
            ribbon_close,
            ribbon_open,
        )
        short_cross = _crossed_under(
            self._prev_ribbon_close,
            self._prev_ribbon_open,
            ribbon_close,
            ribbon_open,
        )
        any_cross = _crossed(
            self._prev_ribbon_close,
            self._prev_ribbon_open,
            ribbon_close,
            ribbon_open,
        )
        rising = filter_val > self._prev_filter
        falling = filter_val < self._prev_filter
        if self.config.use_ma_filter:
            if self.config.use_rising_falling_filter:
                filter_long = rising
                filter_short = falling
            else:
                filter_long = c > filter_val
                filter_short = c < filter_val
        else:
            filter_long = True
            filter_short = True
        self._prev_ribbon_open = ribbon_open
        self._prev_ribbon_close = ribbon_close
        self._prev_filter = filter_val
        if not trade:
            return None
        return long_cross and filter_long, short_cross and filter_short, any_cross

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        period = int(self.config.ribbon_length)
        self._ribbon_open = _TripleEma(period)
        self._ribbon_high = _TripleEma(period)
        self._ribbon_low = _TripleEma(period)
        self._ribbon_close = _TripleEma(period)
        self._source_ha = _HaState()
        self._ribbon_ha = _HaState()
        self._filter_ma = SimpleMovingAverage(int(self.config.filter_length))
        self._prev_filter = None
        self._prev_ribbon_open = None
        self._prev_ribbon_close = None
        self._exit_pending = False
        self._deferred_entry = None
