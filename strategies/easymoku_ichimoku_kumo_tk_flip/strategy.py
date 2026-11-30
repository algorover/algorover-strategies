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


STRATEGY_SLUG = "easymoku-ichimoku-kumo-tk-flip"


class EasymokuIchimokuKumoTkFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    period_multiplier: PositiveFloat = 5.9
    tenkan_base: PositiveInt = 7
    kijun_base: PositiveInt = 22
    senkou_b_base: PositiveInt = 44
    displacement_base: PositiveInt = 22
    allow_long: bool = True
    allow_short: bool = True
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EasymokuIchimokuKumoTkFlip(Strategy):
    """Easymoku Ichimoku cloud, chikou, and sticky TK cross entries.

    FMZ index 4718 — 易经模古市场分析策略Ichimoku-Cloud-Market-Analysis-Strategy.md.
    Executable Pine uses occidental 7-22-44-22 periods scaled by multiplier 5.9,
    KUMO/CHIKOU cloud filters, and sticky Tenkan/Kijun cross state for
    ``strategy.entry`` / ``strategy.close``. Source ``period: 5m`` →
    ``5-MINUTE-LAST-EXTERNAL``.

    Managed runtime contract: one netting position. Openings go only through the
    shared capital-fraction decision with the Runtime exposure snapshot. An
    opposite entry state closes the open position reduce-only first and opens the
    new side only in ``on_position_closed`` once flat with no pending orders. The
    added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar breaches the percentage from the actual average entry, then
    latches (cancel orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: EasymokuIchimokuKumoTkFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        mult = float(config.period_multiplier)
        self._tenkan_period = max(1, round(int(config.tenkan_base) * mult))
        self._kijun_period = max(2, round(int(config.kijun_base) * mult))
        self._senkou_b_period = max(3, round(int(config.senkou_b_base) * mult))
        self._displacement = max(1, round(int(config.displacement_base) * mult))
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        cap = self._senkou_b_period + self._displacement * 2 + 5
        self._highs: deque[float] = deque(maxlen=cap)
        self._lows: deque[float] = deque(maxlen=cap)
        self._closes: deque[float] = deque(maxlen=cap)
        self._senkou_a: deque[float] = deque(maxlen=cap)
        self._senkou_b: deque[float] = deque(maxlen=cap)
        self._prev_tenkan: float | None = None
        self._prev_kijun: float | None = None
        self._tk_state = 0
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
        # Source behaviour: indicator state does not advance while an order is pending.
        pending = self._has_pending()
        state = None if pending else self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if pending or state is None or self._has_pending():
            return
        close = bar.close.as_double()
        if state == "enter_long" and self.config.allow_long and not is_long:
            self._open_or_flip(OrderSide.BUY, close, in_position)
        elif state == "close_long" and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif state == "enter_short" and self.config.allow_short and not is_short:
            self._open_or_flip(OrderSide.SELL, close, in_position)
        elif state == "close_short" and is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _open_or_flip(self, side: OrderSide, price: float, in_position: bool) -> None:
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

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

    @staticmethod
    def _donchian(highs: list[float], lows: list[float], period: int) -> float:
        window_h = highs[-period:]
        window_l = lows[-period:]
        return (max(window_h) + min(window_l)) / 2.0

    def _advance(self, bar: Bar, *, trade: bool) -> str | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        if len(self._closes) < self._senkou_b_period:
            return None

        highs = list(self._highs)
        lows = list(self._lows)
        closes = list(self._closes)
        tenkan = self._donchian(highs, lows, self._tenkan_period)
        kijun = self._donchian(highs, lows, self._kijun_period)
        senkou_b = self._donchian(highs, lows, self._senkou_b_period)
        senkou_a = (tenkan + kijun) / 2.0
        self._senkou_a.append(senkou_a)
        self._senkou_b.append(senkou_b)

        prev_tenkan, prev_kijun = self._prev_tenkan, self._prev_kijun
        if prev_tenkan is not None and prev_kijun is not None:
            if prev_tenkan <= prev_kijun and tenkan > kijun:
                self._tk_state = 1
            elif prev_tenkan >= prev_kijun and tenkan < kijun:
                self._tk_state = -1
        self._prev_tenkan = tenkan
        self._prev_kijun = kijun

        disp = self._displacement
        if len(self._senkou_a) <= 2 * disp:
            return None

        cloud_a = self._senkou_a[-(disp - 1) - 1]
        cloud_b = self._senkou_b[-(disp - 1) - 1]
        chikou_a = self._senkou_a[-(2 * disp) - 1]
        chikou_b = self._senkou_b[-(2 * disp) - 1]

        if close > cloud_a and close > cloud_b:
            kumo = 1
        elif close < cloud_a and close < cloud_b:
            kumo = 0
        else:
            kumo = None

        if close > chikou_a and close > chikou_b:
            chikou = 1
        elif close < chikou_a and close < chikou_b:
            chikou = 0
        else:
            chikou = None

        if not trade or kumo is None or chikou is None:
            return None

        if kumo == 1 and chikou == 1:
            if self._tk_state == 1:
                return "enter_long"
            if self._tk_state == -1:
                return "close_long"
        if kumo == 0 and chikou == 0:
            if self._tk_state == -1:
                return "enter_short"
            if self._tk_state == 1:
                return "close_short"
        return None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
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
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._senkou_a.clear()
        self._senkou_b.clear()
        self._prev_tenkan = None
        self._prev_kijun = None
        self._tk_state = 0
        self._exit_pending = False
        self._deferred_entry = None
