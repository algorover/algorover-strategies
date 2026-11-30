from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ichimoku-uic-condition-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class IchimokuUicConditionFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    conversion_period: PositiveInt = 9
    base_period: PositiveInt = 26
    senkou_b_period: PositiveInt = 52
    displacement: PositiveInt = 26
    long_cond_tk_cross: bool = True
    long_cond_conv_above_base: bool = False
    long_cond_positive_cloud: bool = True
    long_cond_price_above_cloud: bool = True
    long_cond_positive_chikou: bool = True
    long_cond_price_above_conv: bool = True
    short_cond_kj_cross: bool = True
    short_cond_base_above_conv: bool = False
    short_cond_negative_cloud: bool = True
    short_cond_price_below_cloud: bool = True
    short_cond_negative_chikou: bool = True
    short_cond_price_below_base: bool = True
    long_exit_kj_cross: bool = True
    long_exit_negative_chikou: bool = False
    short_exit_tk_cross: bool = True
    short_exit_positive_chikou: bool = False
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class IchimokuUicConditionFlip(Strategy):
    """Ultimate Ichimoku customizable condition entry/exit flip.

    FMZ index 5207 (Customizable-Ichimoku-Cloud-Trading-Strategy.md). Default
    Pine flags: TK cross + positive cloud + price above cloud + positive chikou
    + price above conversion for longs; symmetric shorts; signal exits on
    opposite TK cross. Source ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite entry (or an entry on a signal-exit bar) closes
    reduce-only first and defers the new entry until ``on_position_closed`` proves the
    account flat with no pending orders. The added ``stop_loss_pct`` loss exit (not in the
    source) closes reduce-only when a signal bar breaches the percentage from the actual
    average entry price, then latches (cancel open orders, keep closing) until flat with
    nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    Changelog 2026-08-20 review: short-entry OR gate matches Pine cond 1-5.
    """

    def __init__(self, config: IchimokuUicConditionFlipConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        cap = int(config.senkou_b_period) + int(config.displacement) + 5
        self._highs: deque[float] = deque(maxlen=cap)
        self._lows: deque[float] = deque(maxlen=cap)
        self._closes: deque[float] = deque(maxlen=cap)
        self._senkou_a: deque[float] = deque(maxlen=cap)
        self._senkou_b: deque[float] = deque(maxlen=cap)
        self._prev_tenkan: float | None = None
        self._prev_kijun: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    @staticmethod
    def _donchian(highs: list[float], lows: list[float], period: int) -> float:
        return (max(highs[-period:]) + min(lows[-period:])) / 2.0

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
        state = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if state is None:
            return

        closing = False
        if state["long_exit"] and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
            closing = True
        if state["short_exit"] and is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_short = False
            closing = True
        side: OrderSide | None = None
        if state["long_entry"] and not is_long:
            side = OrderSide.BUY
        elif state["short_entry"] and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if closing:
            # Open only after the close is filled and nothing is pending.
            self._deferred_entry = (side, close)
            return
        if self._has_pending():
            return
        if is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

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

    def _cloud_levels(self) -> tuple[float, float] | None:
        disp = int(self.config.displacement)
        idx = disp - 1
        if len(self._senkou_a) <= idx or len(self._senkou_b) <= idx:
            return None
        span_a = self._senkou_a[-(idx + 1)]
        span_b = self._senkou_b[-(idx + 1)]
        return span_a, span_b

    def _chikou_ref(self) -> float | None:
        disp = int(self.config.displacement)
        lag = disp + 1
        if len(self._closes) <= lag:
            return None
        return self._closes[-(lag + 1)]

    def _long_entry_enabled(self) -> bool:
        cfg = self.config
        return any(
            (
                cfg.long_cond_tk_cross,
                cfg.long_cond_conv_above_base,
                cfg.long_cond_positive_cloud,
                cfg.long_cond_price_above_cloud,
                cfg.long_cond_positive_chikou,
                cfg.long_cond_price_above_conv,
            )
        )

    def _short_entry_enabled(self) -> bool:
        cfg = self.config
        # Pine OR-gate covers cond 1-5 only; cond 6 is AND-only when enabled.
        return any(
            (
                cfg.short_cond_kj_cross,
                cfg.short_cond_base_above_conv,
                cfg.short_cond_negative_cloud,
                cfg.short_cond_price_below_cloud,
                cfg.short_cond_negative_chikou,
            )
        )

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        cp = int(self.config.conversion_period)
        bp = int(self.config.base_period)
        sbp = int(self.config.senkou_b_period)
        if len(self._highs) < sbp or len(self._lows) < sbp:
            return None
        highs = list(self._highs)
        lows = list(self._lows)
        tenkan = self._donchian(highs, lows, cp)
        kijun = self._donchian(highs, lows, bp)
        senkou_a = (tenkan + kijun) / 2.0
        senkou_b = self._donchian(highs, lows, sbp)
        self._senkou_a.append(senkou_a)
        self._senkou_b.append(senkou_b)
        prev_tenkan = self._prev_tenkan
        prev_kijun = self._prev_kijun
        self._prev_tenkan = tenkan
        self._prev_kijun = kijun
        if prev_tenkan is None or prev_kijun is None:
            return None
        cloud = self._cloud_levels()
        chikou_ref = self._chikou_ref()
        if cloud is None:
            return None
        span_a, span_b = cloud
        cfg = self.config
        long_entry = False
        if self._long_entry_enabled():
            long_entry = True
            if cfg.long_cond_tk_cross:
                long_entry &= _crossed_over(prev_tenkan, prev_kijun, tenkan, kijun)
            if cfg.long_cond_conv_above_base:
                long_entry &= tenkan > kijun
            if cfg.long_cond_positive_cloud:
                long_entry &= span_a > span_b
            if cfg.long_cond_price_above_cloud:
                long_entry &= close > span_a and close > span_b
            if cfg.long_cond_positive_chikou and chikou_ref is not None:
                long_entry &= close > chikou_ref
            elif cfg.long_cond_positive_chikou:
                long_entry = False
            if cfg.long_cond_price_above_conv:
                long_entry &= close > tenkan
        short_entry = False
        if self._short_entry_enabled():
            short_entry = True
            if cfg.short_cond_kj_cross:
                short_entry &= _crossed_under(prev_tenkan, prev_kijun, tenkan, kijun)
            if cfg.short_cond_base_above_conv:
                short_entry &= kijun > tenkan
            if cfg.short_cond_negative_cloud:
                short_entry &= span_a < span_b
            if cfg.short_cond_price_below_cloud:
                short_entry &= close < span_a and close < span_b
            if cfg.short_cond_negative_chikou and chikou_ref is not None:
                short_entry &= close < chikou_ref
            elif cfg.short_cond_negative_chikou:
                short_entry = False
            if cfg.short_cond_price_below_base:
                short_entry &= close < kijun
        long_exit = False
        if cfg.long_exit_kj_cross or cfg.long_exit_negative_chikou:
            long_exit = True
            if cfg.long_exit_kj_cross:
                long_exit &= _crossed_under(prev_tenkan, prev_kijun, tenkan, kijun)
            if cfg.long_exit_negative_chikou and chikou_ref is not None:
                long_exit &= close < chikou_ref
            elif cfg.long_exit_negative_chikou:
                long_exit = False
        short_exit = False
        if cfg.short_exit_tk_cross or cfg.short_exit_positive_chikou:
            short_exit = True
            if cfg.short_exit_tk_cross:
                short_exit &= _crossed_over(prev_tenkan, prev_kijun, tenkan, kijun)
            if cfg.short_exit_positive_chikou and chikou_ref is not None:
                short_exit &= close > chikou_ref
            elif cfg.short_exit_positive_chikou:
                short_exit = False
        if not trade:
            return None
        return {
            "long_entry": long_entry,
            "short_entry": short_entry,
            "long_exit": long_exit,
            "short_exit": short_exit,
        }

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._senkou_a.clear()
        self._senkou_b.clear()
        self._prev_tenkan = None
        self._prev_kijun = None
        self._exit_pending = False
        self._deferred_entry = None
