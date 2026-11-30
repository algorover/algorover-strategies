from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class MylanguagePctAnchorGridPyramidConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_start_units: int = 10
    long_start_units: int = 0
    profit_distance_pct: PositiveFloat = 0.02
    loss_add_distance_pct: PositiveFloat = 0.02
    add_units: PositiveInt = 1
    reduce_units: PositiveInt = 1
    max_pyramid_legs: PositiveInt = 60
    notional_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 5


class MylanguagePctAnchorGridPyramid(Strategy):
    """MyLanguage percent anchor grid with independent long/short pyramid legs.

    FMZ index 5779 (麦语言网格策略.md). Executable MyLanguage anchors V1 to close after
    each action; long profit at ``V1/(1-y)``, long add at ``V1*(1-s)``; mirrored for shorts.
    Defaults open short ``ktkc=10`` with ``dtkc=0``. Source has no chart period; uses
    ``1-HOUR-LAST-EXTERNAL`` on NETTING futures. ``MULTSIG`` cap mapped to
    ``max_pyramid_legs=60``. Each add/reduce uses ``instrument.min_quantity``.
    """

    def __init__(self, config: MylanguagePctAnchorGridPyramidConfig) -> None:
        super().__init__(config)
        if config.notional_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._anchor: float | None = None
        self._legs = 0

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
        self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool]:
        close = bar.close.as_double()
        opened = reduced = added = False
        if not trade:
            return opened, reduced, added, False

        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        is_flat = self.portfolio.is_flat(trade_id)
        y = float(self.config.profit_distance_pct)
        s = float(self.config.loss_add_distance_pct)

        if trade and is_flat and self._anchor is None:
            if int(self.config.long_start_units) > 0:
                if self._submit_legs(OrderSide.BUY, int(self.config.long_start_units)):
                    opened = True
                    self._anchor = close
            elif int(self.config.short_start_units) > 0:
                if self._submit_legs(OrderSide.SELL, int(self.config.short_start_units)):
                    opened = True
                    self._anchor = close

        if self._anchor is None:
            if trade and not is_flat:
                self._anchor = close
            return opened, reduced, added, False

        if trade and not self._has_pending():
            if is_long:
                if close > self._anchor / (1.0 - y):
                    if self._submit_legs(OrderSide.SELL, int(self.config.reduce_units), reduce_only=True):
                        reduced = True
                        self._anchor = close
                if close < self._anchor * (1.0 - s):
                    if self._submit_legs(OrderSide.BUY, int(self.config.add_units)):
                        added = True
                        self._anchor = close
            elif is_short:
                if close < self._anchor / (1.0 + y):
                    if self._submit_legs(OrderSide.BUY, int(self.config.reduce_units), reduce_only=True):
                        reduced = True
                        self._anchor = close
                if close > self._anchor * (1.0 + s):
                    if self._submit_legs(OrderSide.SELL, int(self.config.add_units)):
                        added = True
                        self._anchor = close

        if trade and is_flat:
            self._anchor = None
            self._legs = 0
        return opened, reduced, added, False

    def _submit_legs(self, side: OrderSide, units: int, *, reduce_only: bool = False) -> bool:
        assert self.instrument is not None
        if units <= 0:
            return False
        if not reduce_only and self._legs + units > int(self.config.max_pyramid_legs):
            return False
        leg_qty = self.instrument.min_quantity
        leg_raw = leg_qty.as_double() if hasattr(leg_qty, "as_double") else float(leg_qty)
        total = leg_raw * units
        try:
            qty = self.instrument.make_qty(total, round_down=True)
        except ValueError:
            return False
        if float(qty.as_double() if hasattr(qty, "as_double") else qty) <= 0.0:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
                reduce_only=reduce_only,
            ),
        )
        if reduce_only:
            self._legs = max(0, self._legs - units)
        else:
            self._legs += units
        return True

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._anchor = None
        self._legs = 0
