from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _DivergenceEngine:
    """Pivot-based oscillator divergence detector aligned to Pine ``pivotlow``/``pivothigh``."""

    def __init__(
        self,
        left: int,
        right: int,
        range_lower: int,
        range_upper: int,
        *,
        plot_bull: bool,
        plot_hidden_bull: bool,
    ) -> None:
        self._left = left
        self._right = right
        self._window = left + right + 1
        self._range_lower = range_lower
        self._range_upper = range_upper
        self._plot_bull = plot_bull
        self._plot_hidden_bull = plot_hidden_bull
        self._oscs: deque[float] = deque(maxlen=self._window)
        self._lows: deque[float] = deque(maxlen=self._window)
        self._prev_pl_osc: float | None = None
        self._prev_pl_low: float | None = None
        self._bars_since_pl: int | None = None

    def update(self, osc: float, low: float) -> tuple[bool, bool]:
        self._oscs.append(osc)
        self._lows.append(low)
        bull = hidden_bull = False
        if len(self._oscs) < self._window:
            return bull, hidden_bull

        center = self._left
        oscs = list(self._oscs)
        lows = list(self._lows)
        pl_found = oscs[center] <= min(oscs[:center] + oscs[center + 1 :])
        if pl_found:
            pivot_osc = oscs[center]
            pivot_low = lows[center]
            in_range = (
                self._bars_since_pl is not None
                and self._range_lower <= self._bars_since_pl <= self._range_upper
            )
            if self._prev_pl_osc is not None and self._prev_pl_low is not None and in_range:
                osc_hl = pivot_osc > self._prev_pl_osc
                price_ll = pivot_low < self._prev_pl_low
                osc_ll = pivot_osc < self._prev_pl_osc
                price_hl = pivot_low > self._prev_pl_low
                if self._plot_bull and price_ll and osc_hl:
                    bull = True
                if self._plot_hidden_bull and price_hl and osc_ll:
                    hidden_bull = True
            self._prev_pl_osc = pivot_osc
            self._prev_pl_low = pivot_low
            self._bars_since_pl = 0
        elif self._bars_since_pl is not None:
            self._bars_since_pl += 1
        return bull, hidden_bull

    def reset(self) -> None:
        self._oscs.clear()
        self._lows.clear()
        self._prev_pl_osc = None
        self._prev_pl_low = None
        self._bars_since_pl = None


class PivotRsiDivergenceLongConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 5
    long_rsi_period: PositiveInt = 50
    pivot_left: PositiveInt = 1
    pivot_right: PositiveInt = 3
    range_upper: PositiveInt = 60
    range_lower: PositiveInt = 5
    take_profit_rsi_level: PositiveFloat = 75.0
    stop_loss_enabled: bool = False
    stop_loss_pct: PositiveFloat = 8.0
    add_on_rsi_cross: PositiveFloat = 20.0
    notional_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 90


class PivotRsiDivergenceLong(Strategy):
    """RSI pivot divergence long with long-RSI filter and scaled partial exits.

    FMZ index 3649 (Pivot-based-RSI-Divergence-Strategy.md). Long-only Pine:
    ``strategy.entry`` when long RSI >= 50 and regular/hidden bullish RSI divergences,
    or when already long and short RSI crosses above 20. Partial ``strategy.close``
    legs on long-RSI level/cross thresholds; full exit on long RSI cross under 30 or
    optional 8% stop. Bearish divergences are plot-only. Source ``period: 5m`` →
    ``5-MINUTE-LAST-EXTERNAL``. Pyramiding approximated via repeated entries on signals.
    """

    def __init__(self, config: PivotRsiDivergenceLongConfig) -> None:
        super().__init__(config)
        if config.notional_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._short_rsi = RelativeStrengthIndex(
            int(config.rsi_period),
            ma_type=MovingAverageType.WILDER,
        )
        self._long_rsi = RelativeStrengthIndex(
            int(config.long_rsi_period),
            ma_type=MovingAverageType.WILDER,
        )
        self._engine = _DivergenceEngine(
            int(config.pivot_left),
            int(config.pivot_right),
            int(config.range_lower),
            int(config.range_upper),
            plot_bull=True,
            plot_hidden_bull=True,
        )
        self._prev_short_rsi = 0.0
        self._prev_long_rsi = 0.0
        self._tp1_done = self._tp2_done = self._tp3_done = self._tp4_done = False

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
        prev_short_rsi = self._prev_short_rsi
        prev_long_rsi = self._prev_long_rsi
        state = self._advance(bar, trade=True)
        if state is None or self._has_pending():
            return

        close = bar.close.as_double()
        short_rsi, long_rsi, div_entry = state
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        add_on = is_long and crossed_over(
            prev_short_rsi,
            float(self.config.add_on_rsi_cross),
            short_rsi,
            float(self.config.add_on_rsi_cross),
        )
        long_entry = div_entry or add_on

        if long_entry:
            self._enter(OrderSide.BUY, close)
            is_long = True

        if not is_long:
            return

        if self._should_full_exit(close, long_rsi, prev_long_rsi):
            self._flatten()
            return

        self._maybe_partial_take(long_rsi, prev_long_rsi)

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[float, float, bool] | None:
        close = bar.close.as_double()
        low = bar.low.as_double()
        self._short_rsi.update_raw(close)
        self._long_rsi.update_raw(close)
        if not self._short_rsi.initialized or not self._long_rsi.initialized:
            return None

        short_rsi = float(self._short_rsi.value)
        long_rsi = float(self._long_rsi.value)
        bull, hidden_bull = self._engine.update(short_rsi, low)

        long_entry = False
        if trade:
            long_entry = long_rsi >= 50.0 and (bull or hidden_bull)

        self._prev_short_rsi = short_rsi
        self._prev_long_rsi = long_rsi
        if not trade:
            return None
        return short_rsi, long_rsi, long_entry

    def _should_full_exit(self, close: float, long_rsi: float, prev_long_rsi: float) -> bool:
        if crossed_under(prev_long_rsi, 30.0, long_rsi, 30.0):
            return True
        if not self.config.stop_loss_enabled:
            return False
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return False
        avg = float(positions[0].avg_px_open)
        stop = avg * (1.0 - float(self.config.stop_loss_pct) / 100.0)
        return close < stop

    def _maybe_partial_take(self, long_rsi: float, prev_long_rsi: float) -> None:
        prev = prev_long_rsi
        tp_level = float(self.config.take_profit_rsi_level)
        if not self._tp1_done and (
            long_rsi >= tp_level or crossed_over(prev, 90.0, long_rsi, 90.0)
        ):
            self._partial_close(0.75)
            self._tp1_done = True
        if not self._tp2_done and crossed_over(prev, 70.0, long_rsi, 70.0):
            self._partial_close(0.75)
            self._tp2_done = True
        if not self._tp3_done and crossed_over(prev, 65.0, long_rsi, 65.0):
            self._partial_close(0.50)
            self._tp3_done = True
        if not self._tp4_done and crossed_over(prev, 60.0, long_rsi, 60.0):
            self._partial_close(0.50)
            self._tp4_done = True

    def _partial_close(self, fraction: float) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        pos = positions[0]
        raw = float(pos.quantity) * fraction
        assert self.instrument is not None
        try:
            qty = self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return
        if qty is None or float(qty) <= 0.0:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=qty,
                reduce_only=True,
            ),
        )

    def _flatten(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._tp1_done = self._tp2_done = self._tp3_done = self._tp4_done = False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        balance = account.balance_total(self.instrument.settlement_currency) if account else None
        if balance is None:
            return None
        raw = balance.as_double() * self.config.notional_fraction / (
            price * float(self.instrument.multiplier)
        )
        try:
            return self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._short_rsi.reset()
        self._long_rsi.reset()
        self._engine.reset()
        self._prev_short_rsi = 0.0
        self._prev_long_rsi = 0.0
        self._tp1_done = self._tp2_done = self._tp3_done = self._tp4_done = False
