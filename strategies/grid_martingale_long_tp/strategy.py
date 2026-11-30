from __future__ import annotations

import math
from datetime import timedelta
from decimal import ROUND_HALF_UP, Decimal

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def grid_level(price: float, grid_size_pct: float) -> float:
    step = price * float(grid_size_pct) / 100.0
    if step <= 0.0:
        return price
    return math.floor(price / step) * step


def martingale_leg_fraction(
    order_index: int,
    *,
    base_fraction: float,
    multifactor: float,
    scale_from_order: int,
    precision: int,
) -> float:
    size = Decimal(str(base_fraction))
    multi = Decimal(str(multifactor))
    quant = Decimal("1").scaleb(-precision)
    for i in range(1, order_index + 1):
        if i >= scale_from_order:
            size = (size * multi).quantize(quant, rounding=ROUND_HALF_UP)
    return float(size)


class GridMartingaleLongTpConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    grid_size_pct: PositiveFloat = 0.5
    start_lot_fraction: PositiveFloat = 0.01
    scale_from_order: PositiveInt = 2
    multifactor: PositiveFloat = 1.5
    lot_precision: PositiveInt = 2
    max_open_orders: PositiveInt = 10
    take_profit_pct: PositiveFloat = 1.0
    warmup_days: PositiveInt = 30


class GridMartingaleLongTp(Strategy):
    """Long-only Martingale grid adds on lower grid steps; flat at average TP.

    FMZ index 3592 (Grid-based-Long-Martingale-Dynamic-Position-Grid-Trading-Strategy.md).
    Pine uses absolute ``gridSize`` and ``takeProfit`` points on a low-priced asset;
    defaults converted to ``grid_size_pct`` / ``take_profit_pct``. Adds when the
    current grid level drops below the prior bar or last entry; sizes legs with
    ``multifactor`` after ``scale_from_order``. Closes all when ``high`` reaches
    average entry plus take-profit percent. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``; limit entries approximated at bar close.

    Changelog 2026-08-17: B-class absolute grid/tp converted to pct; bar-close
    market entries replace limit+slippage legs.
    Changelog 2026-08-17: Martingale lot rounds inside the multiply loop like
    Pine ``round(res * multi, precision)``.
    """

    def __init__(self, config: GridMartingaleLongTpConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._prev_grid_level: float | None = None
        self._entry_levels: list[float] = []
        self._sum_price_orders = 0.0
        self._entry_lot = 0.0
        self._frozen_equity: float | None = None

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
            self._sync_grid(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        current_grid = grid_level(close, float(self.config.grid_size_pct))
        is_long = self.portfolio.is_net_long(self.config.instrument_id)

        if self._entry_lot > 0.0 and self._sum_price_orders > 0.0:
            avg_entry = self._sum_price_orders / self._entry_lot
            tp_price = avg_entry * (1.0 + float(self.config.take_profit_pct) / 100.0)
            if high >= tp_price:
                self.cancel_all_orders(self.config.instrument_id)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_cycle()
                self._prev_grid_level = current_grid
                return

        if self._has_pending():
            self._prev_grid_level = current_grid
            return

        num_open = len(self._entry_levels)
        can_buy = num_open < int(self.config.max_open_orders)
        grid_fell = (
            self._prev_grid_level is not None and current_grid < self._prev_grid_level
        )

        if can_buy and grid_fell:
            if num_open == 0:
                self._open_leg(current_grid, close, order_index=0)
            elif current_grid < self._entry_levels[-1]:
                self._open_leg(current_grid, close, order_index=num_open)

        self._prev_grid_level = current_grid

    def _open_leg(self, grid_price: float, close: float, *, order_index: int) -> None:
        fraction = martingale_leg_fraction(
            order_index,
            base_fraction=float(self.config.start_lot_fraction),
            multifactor=float(self.config.multifactor),
            scale_from_order=int(self.config.scale_from_order),
            precision=int(self.config.lot_precision),
        )
        quantity = self._qty(close, fraction)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        qty = float(quantity)
        self._entry_levels.append(grid_price)
        self._sum_price_orders += grid_price * qty
        self._entry_lot += qty

    def _sync_grid(self, close: float) -> None:
        self._prev_grid_level = grid_level(close, float(self.config.grid_size_pct))

    def _reset_cycle(self) -> None:
        self._entry_levels.clear()
        self._sum_price_orders = 0.0
        self._entry_lot = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float, fraction: float):
        assert self.instrument is not None
        if self._frozen_equity is None:
            account = self.cache.account_for_venue(self.config.instrument_id.venue)
            balance = account.balance_total(self.instrument.settlement_currency) if account else None
            if balance is None:
                return None
            self._frozen_equity = balance.as_double()
        raw = self._frozen_equity * fraction / (price * float(self.instrument.multiplier))
        try:
            return self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._prev_grid_level = None
        self._reset_cycle()
        self._frozen_equity = None
