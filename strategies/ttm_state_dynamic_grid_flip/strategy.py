from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def ttm_state(
    *,
    close: float,
    low_ma: float,
    high_ma: float,
) -> int:
    low_third = (high_ma - low_ma) / 3.0 + low_ma
    high_third = 2.0 * (high_ma - low_ma) / 3.0 + low_ma
    if close > high_third:
        return 1
    if close < low_third:
        return 0
    return -1


class TtmStateDynamicGridFlipConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ttm_period: PositiveInt = 6
    grid_levels: PositiveInt = 5
    grid_spacing: PositiveFloat = 0.01
    leg_fraction: PositiveFloat = 0.0005
    max_pyramid_legs: PositiveInt = 5
    warmup_days: PositiveInt = 30


class TtmStateDynamicGridFlip(Strategy):
    """TTM EMA band state drives a directional percentage grid.

    FMZ index 5424 (Trend-Following-Dynamic-Grid-Position-Sizing-Strategy.md).
    ``ttmState`` from EMA(high/low) thirds; on state flip away from neutral, reset
    grid base and direction. Each level fires ``strategy.entry`` long/short when
    price touches buy/sell grid lines. Source ``period: 1m`` →
    ``1-MINUTE-LAST-EXTERNAL``. ``leg_fraction`` splits fixed notional across levels;
    ``max_pyramid_legs`` aligns with Pine grid level count.

    Changelog 2026-08-21: initial port.
    Changelog 2026-08-21: review — net-derived leg sync, projected-net grid loop.
    """

    def __init__(self, config: TtmStateDynamicGridFlipConfig) -> None:
        super().__init__(config)
        if config.leg_fraction * config.grid_levels > 1.0:
            raise ValueError("leg_fraction * grid_levels must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._low_ema = ExponentialMovingAverage(int(config.ttm_period))
        self._high_ema = ExponentialMovingAverage(int(config.ttm_period))
        self._lows: deque[float] = deque(maxlen=2)
        self._highs: deque[float] = deque(maxlen=2)
        self._grid_base = 0.0
        self._grid_direction = -1
        self._long_legs = 0
        self._short_legs = 0
        self._sizing_balance_cap: float | None = None
        self._triggered_levels: set[tuple[int, OrderSide, int]] = set()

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        close = bar.close.as_double()
        self._sync_leg_counters(close)
        self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> None:
        low = bar.low.as_double()
        high = bar.high.as_double()
        close = bar.close.as_double()
        self._low_ema.update_raw(low)
        self._high_ema.update_raw(high)
        self._lows.append(low)
        self._highs.append(high)
        if not self._low_ema.initialized or not self._high_ema.initialized:
            return

        state = ttm_state(
            close=close,
            low_ma=self._low_ema.value,
            high_ma=self._high_ema.value,
        )
        if state != -1 and state != self._grid_direction:
            self._grid_base = close
            self._grid_direction = state
            self._triggered_levels.clear()

        if not trade or self._grid_base <= 0.0 or self._grid_direction == -1:
            return

        spacing = float(self.config.grid_spacing)
        levels = int(self.config.grid_levels)
        base = self._grid_base
        direction = self._grid_direction
        projected_net = self._net_qty()

        for index in range(levels):
            multiplier = (index + 1) * spacing
            if direction == 1:
                buy_level = base * (1.0 - multiplier)
                sell_level = base * (1.0 + multiplier)
                buy_key = (direction, OrderSide.BUY, index)
                sell_key = (direction, OrderSide.SELL, index)
                if low <= buy_level and buy_key not in self._triggered_levels:
                    previous_net = projected_net
                    projected_net = self._submit_leg(
                        OrderSide.BUY,
                        close,
                        projected_net=projected_net,
                    )
                    if projected_net != previous_net:
                        self._triggered_levels.add(buy_key)
                if high >= sell_level and sell_key not in self._triggered_levels:
                    previous_net = projected_net
                    projected_net = self._submit_leg(
                        OrderSide.SELL,
                        close,
                        projected_net=projected_net,
                    )
                    if projected_net != previous_net:
                        self._triggered_levels.add(sell_key)
            else:
                buy_level = base * (1.0 + multiplier)
                sell_level = base * (1.0 - multiplier)
                buy_key = (direction, OrderSide.BUY, index)
                sell_key = (direction, OrderSide.SELL, index)
                if high >= buy_level and buy_key not in self._triggered_levels:
                    previous_net = projected_net
                    projected_net = self._submit_leg(
                        OrderSide.BUY,
                        close,
                        projected_net=projected_net,
                    )
                    if projected_net != previous_net:
                        self._triggered_levels.add(buy_key)
                if low <= sell_level and sell_key not in self._triggered_levels:
                    previous_net = projected_net
                    projected_net = self._submit_leg(
                        OrderSide.SELL,
                        close,
                        projected_net=projected_net,
                    )
                    if projected_net != previous_net:
                        self._triggered_levels.add(sell_key)
        self._sync_leg_counters(close)

    def _submit_leg(
        self,
        side: OrderSide,
        price: float,
        *,
        projected_net: float,
    ) -> float:
        quantity = self._qty(price, fraction=float(self.config.leg_fraction))
        if quantity is None:
            return projected_net
        qty = quantity.as_double()
        delta = qty if side == OrderSide.BUY else -qty
        next_net = projected_net + delta
        max_legs = int(self.config.max_pyramid_legs)
        cur_long, cur_short = self._estimate_legs(projected_net, price)
        next_long, next_short = self._estimate_legs(next_net, price)
        if next_long > cur_long and next_long > max_legs:
            return projected_net
        if next_short > cur_short and next_short > max_legs:
            return projected_net
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._long_legs = next_long
        self._short_legs = next_short
        return next_net

    def _estimate_legs(self, net: float, price: float) -> tuple[int, int]:
        leg = self._qty(price, fraction=float(self.config.leg_fraction))
        if leg is None:
            return 0, 0
        leg_size = float(leg)
        if leg_size <= 0.0 or abs(net) < leg_size * 0.05:
            return 0, 0
        estimated = min(int(self.config.max_pyramid_legs), max(1, int(round(abs(net) / leg_size))))
        if net > 0.0:
            return estimated, 0
        if net < 0.0:
            return 0, estimated
        return 0, 0

    def _net_qty(self) -> float:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return 0.0
        pos = positions[0]
        qty = float(pos.quantity)
        return qty if pos.is_long else -qty

    def _sync_leg_counters(self, price: float) -> None:
        self._long_legs, self._short_legs = self._estimate_legs(self._net_qty(), price)

    def _qty(self, price: float, *, fraction: float):
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        balance = account.balance_total(self.instrument.settlement_currency) if account else None
        if balance is None or price <= 0.0:
            return None
        available = balance.as_double()
        if available <= 0.0:
            return None
        if self._sizing_balance_cap is None:
            self._sizing_balance_cap = available
        capital = min(available, self._sizing_balance_cap)
        raw = capital * fraction / (price * float(self.instrument.multiplier))
        try:
            return self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._lows.clear()
        self._highs.clear()
        self._grid_base = 0.0
        self._grid_direction = -1
        self._long_legs = 0
        self._short_legs = 0
        self._sizing_balance_cap = None
        self._triggered_levels.clear()
