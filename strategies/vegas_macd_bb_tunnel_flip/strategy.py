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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "vegas-macd-bb-tunnel-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def evaluate_vegas_tunnel_signals(
    *,
    prev_close: float,
    prev_low: float,
    prev_high: float,
    close: float,
    low: float,
    high: float,
    prev_f1: float,
    prev_f3: float,
    prev_f4: float,
    prev_f5: float | None,
    prev_f6: float | None,
    f1: float,
    f3: float,
    f4: float,
    f5: float | None,
    f6: float | None,
    f7: float | None,
    macd: float,
    upper: float,
    lower: float,
    prev_upper: float,
    prev_lower: float,
    upper_exit_scale: float,
    lower_exit_scale: float,
) -> dict[str, bool]:
    """Return Pine entry/exit booleans for one completed bar."""
    upper_exit = upper * upper_exit_scale
    prev_upper_exit = prev_upper * upper_exit_scale
    lower_exit = lower * lower_exit_scale
    prev_lower_exit = prev_lower * lower_exit_scale

    buy = _crossed_under(prev_f3, prev_f1, f3, f1) and macd > 0.0
    buy1 = (
        f6 is not None
        and _crossed_over(prev_low, prev_f3, low, f3)
        and macd > 0.0
        and f3 > f6
    )
    buy3 = _crossed_under(prev_low, prev_f1, low, f1) and macd > 0.0 and f1 > f4
    buy4 = (
        f5 is not None
        and prev_f5 is not None
        and _crossed_under(prev_low, prev_f5, low, f5)
        and macd > 0.0
        and f4 > f5
    )

    buyclose = (
        f5 is not None
        and prev_f5 is not None
        and _crossed_under(prev_f3, prev_f5, f3, f5)
    )
    buyclose1 = (
        macd < 0.0
        or (f6 is not None and f3 < f6)
        or _crossed_under(prev_close, prev_upper_exit, close, upper_exit)
    )
    buyclose3 = macd < 0.0 or f1 < f4 or _crossed_under(prev_close, prev_upper_exit, close, upper_exit)
    buyclose4 = (
        macd < 0.0
        or (f6 is not None and f4 < f6)
        or _crossed_under(prev_close, prev_upper_exit, close, upper_exit)
    )

    sell1 = (
        f6 is not None
        and _crossed_under(prev_high, prev_f1, high, f1)
        and macd < 0.0
        and f1 < f3
        and f3 < f6
    )
    sell2 = (
        f6 is not None
        and _crossed_under(prev_high, prev_f4, high, f4)
        and macd < 0.0
        and f4 < f6
    )
    sell3 = (
        f6 is not None
        and prev_f6 is not None
        and _crossed_under(prev_high, prev_f6, high, f6)
        and macd < 0.0
    )

    sellclose1 = (
        macd > 0.0
        or f1 > f4
        or _crossed_under(prev_lower_exit, prev_close, lower_exit, close)
    )
    sellclose2 = (
        macd > 0.0
        or (f6 is not None and f4 > f6)
        or _crossed_under(prev_lower, prev_close, lower, close)
    )
    sellclose3 = (
        macd > 0.0
        or (f6 is not None and f7 is not None and f6 > f7)
        or _crossed_under(prev_lower, prev_close, lower, close)
    )

    return {
        "enter_long": buy or buy1 or buy3 or buy4,
        "close_long": buyclose or buyclose1 or buyclose3 or buyclose4,
        "enter_short": sell1 or sell2 or sell3,
        "close_short": sellclose1 or sellclose2 or sellclose3,
    }


class VegasMacdBbTunnelFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_short_tunnel: PositiveInt = 36
    ema_short_tunnel2: PositiveInt = 43
    ema_mid_tunnel: PositiveInt = 144
    ema_mid_tunnel2: PositiveInt = 169
    ema_long_tunnel: PositiveInt = 576
    ema_long_tunnel2: PositiveInt = 676
    ema_anchor: PositiveInt = 2304
    macd_fast_length: PositiveInt = 48
    macd_slow_length: PositiveInt = 56
    bb_length: PositiveInt = 20
    bb_std: PositiveFloat = 2.0
    upper_exit_scale: PositiveFloat = 0.999
    lower_exit_scale: PositiveFloat = 0.999
    warmup_days: PositiveInt = 2500
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class VegasMacdBbTunnelFlip(Strategy):
    """Vegas EMA tunnel entries filtered by simplified MACD and BB exits.

    FMZ index 5089 (移動的Vegas通道穿越策略Moving-Vegas-Channel-Crossover-Strategy.md).
    Pine uses named long/short legs (buy/buy1/buy3/buy4 and sell1/2/3); NETTING maps
    them to OR-combined enter/close booleans on one net position. MACD is
    ``ema(close,48)-ema(close,56)`` without a signal line. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``; ``inDateRange`` is hardcoded true.
    Changelog 2026-08-20: gate f5/f6/f7 per leg instead of blocking all signals
    until EMA2304 initializes (Pine evaluates shorter legs immediately).

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A flip closes the open
    position reduce-only first and opens only in ``on_position_closed`` once flat with
    no pending orders. The source has no loss exit, so a ``stop_loss_pct`` stop from
    the actual average fill (``avg_px_open``) is checked on completed bars; it cancels
    open orders and closes reduce-only, latched until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    percent loss exit from avg_px_open and exit latch.
    """

    def __init__(self, config: VegasMacdBbTunnelFlipConfig) -> None:
        super().__init__(config)
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("macd_fast_length must be less than macd_slow_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_f1 = ExponentialMovingAverage(int(config.ema_short_tunnel))
        self._ema_f3 = ExponentialMovingAverage(int(config.ema_mid_tunnel))
        self._ema_f4 = ExponentialMovingAverage(int(config.ema_mid_tunnel2))
        self._ema_f5 = ExponentialMovingAverage(int(config.ema_long_tunnel))
        self._ema_f6 = ExponentialMovingAverage(int(config.ema_long_tunnel2))
        self._ema_f7 = ExponentialMovingAverage(int(config.ema_anchor))
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast_length))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow_length))
        window = int(config.bb_length)
        self._closes: deque[float] = deque(maxlen=window)
        self._prev_close: float | None = None
        self._prev_low: float | None = None
        self._prev_high: float | None = None
        self._prev_f1: float | None = None
        self._prev_f3: float | None = None
        self._prev_f4: float | None = None
        self._prev_f5: float | None = None
        self._prev_f6: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None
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
        stop_hit = in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        close = bar.close.as_double()

        long_open = is_long and not signals["close_long"]
        short_open = is_short and not signals["close_short"]
        entry: tuple[OrderSide, float] | None = None
        if signals["enter_long"] and not long_open:
            entry = (OrderSide.BUY, close)
        elif signals["enter_short"] and not short_open:
            entry = (OrderSide.SELL, close)
        if in_position and (entry is not None or not (long_open or short_open)):
            # Close reduce-only first; a new side opens only once actually flat.
            self._deferred_entry = entry
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if entry is not None:
            self._enter(*entry)

    def _bb_bands(self) -> tuple[float | None, float | None, float | None]:
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None, None, None
        window = list(self._closes)[-length:]
        basis = sum(window) / length
        variance = sum((value - basis) ** 2 for value in window) / length
        deviation = variance**0.5
        mult = float(self.config.bb_std)
        return basis, basis + mult * deviation, basis - mult * deviation

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        prev_close = self._prev_close
        prev_low = self._prev_low
        prev_high = self._prev_high
        prev_f1 = self._prev_f1
        prev_f3 = self._prev_f3
        prev_f4 = self._prev_f4
        prev_f5 = self._prev_f5
        prev_f6 = self._prev_f6
        prev_upper = self._prev_upper
        prev_lower = self._prev_lower

        self._closes.append(close)
        self._ema_f1.update_raw(close)
        self._ema_f3.update_raw(close)
        self._ema_f4.update_raw(close)
        self._ema_f5.update_raw(close)
        self._ema_f6.update_raw(close)
        self._ema_f7.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)

        ready = all(
            indicator.initialized
            for indicator in (
                self._ema_f1,
                self._ema_f3,
                self._ema_f4,
                self._macd_fast,
                self._macd_slow,
            )
        )
        _, upper, lower = self._bb_bands()
        if not ready or upper is None or lower is None:
            return None

        f1 = float(self._ema_f1.value)
        f3 = float(self._ema_f3.value)
        f4 = float(self._ema_f4.value)
        f5 = float(self._ema_f5.value) if self._ema_f5.initialized else None
        f6 = float(self._ema_f6.value) if self._ema_f6.initialized else None
        f7 = float(self._ema_f7.value) if self._ema_f7.initialized else None
        macd = float(self._macd_fast.value) - float(self._macd_slow.value)

        self._prev_close = close
        self._prev_low = low
        self._prev_high = high
        self._prev_f1 = f1
        self._prev_f3 = f3
        self._prev_f4 = f4
        self._prev_f5 = f5
        self._prev_f6 = f6
        self._prev_upper = upper
        self._prev_lower = lower

        if (
            not trade
            or prev_close is None
            or prev_low is None
            or prev_high is None
            or prev_f1 is None
            or prev_f3 is None
            or prev_f4 is None
            or prev_upper is None
            or prev_lower is None
        ):
            return None

        return evaluate_vegas_tunnel_signals(
            prev_close=prev_close,
            prev_low=prev_low,
            prev_high=prev_high,
            close=close,
            low=low,
            high=high,
            prev_f1=prev_f1,
            prev_f3=prev_f3,
            prev_f4=prev_f4,
            prev_f5=prev_f5,
            prev_f6=prev_f6,
            f1=f1,
            f3=f3,
            f4=f4,
            f5=f5,
            f6=f6,
            f7=f7,
            macd=macd,
            upper=upper,
            lower=lower,
            prev_upper=prev_upper,
            prev_lower=prev_lower,
            upper_exit_scale=float(self.config.upper_exit_scale),
            lower_exit_scale=float(self.config.lower_exit_scale),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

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
        self._closes.clear()
        for indicator in (
            self._ema_f1,
            self._ema_f3,
            self._ema_f4,
            self._ema_f5,
            self._ema_f6,
            self._ema_f7,
            self._macd_fast,
            self._macd_slow,
        ):
            indicator.reset()
        self._prev_close = None
        self._prev_low = None
        self._prev_high = None
        self._prev_f1 = None
        self._prev_f3 = None
        self._prev_f4 = None
        self._prev_f5 = None
        self._prev_f6 = None
        self._prev_upper = None
        self._prev_lower = None
        self._exit_pending = False
        self._deferred_entry = None
