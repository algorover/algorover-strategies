from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class SmaDeviationGapFlipConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_length: PositiveInt = 3
    deviation_limit_pct: PositiveFloat = 10.0
    allow_long: bool = True
    allow_short: bool = True
    notional_fraction: PositiveFloat = 1.0
    max_pyramid_legs: PositiveInt = 5
    warmup_days: PositiveInt = 30


class SmaDeviationGapFlip(Strategy):
    """Close-to-SMA deviation gap flip with mid-band flat.

    FMZ index 5518 (Gap-Trading-Moving-Average-Strategy.md). ``ind = (close/sma-1)*100``;
    long when ``ind < -limit``, short when ``ind > limit``, flat when ``|ind| < limit``.
    Close opposite side before reversing. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Calendar date gate always open — omitted. Pine ``capital=100`` → ``notional_fraction=1``.
    Pine ``pyramiding=5`` re-adds each bar while ``up``/``dn`` holds; leg qty frozen after
    first entry like Pine ``lot[1]``. 2026-08-21: added pyramid legs + cached leg qty.
    """

    def __init__(self, config: SmaDeviationGapFlipConfig) -> None:
        super().__init__(config)
        if config.notional_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        if config.max_pyramid_legs > 5:
            raise ValueError("max_pyramid_legs must be <= 5")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sma = SimpleMovingAverage(int(config.sma_length))
        self._open_legs = 0
        self._leg_qty = None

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
        long_sig, short_sig, exit_sig = self._advance(bar, trade=True)
        if self._has_pending():
            return

        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        close = bar.close.as_double()
        max_legs = int(self.config.max_pyramid_legs)

        if long_sig and self.config.allow_long:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
                self._reset_legs()
                is_short = False
            if not is_short and self._open_legs < max_legs:
                self._add_leg(OrderSide.BUY, close)
                is_long = True
        if short_sig and self.config.allow_short:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
                self._reset_legs()
                is_long = False
            if not is_long and self._open_legs < max_legs:
                self._add_leg(OrderSide.SELL, close)
                is_short = True
        if exit_sig and (is_long or is_short):
            self.close_all_positions(trade_id, reduce_only=True)
            self._reset_legs()

    def _ohlc4(self, bar: Bar) -> float:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        return (open_ + high + low + close) / 4.0

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool]:
        close = bar.close.as_double()
        self._sma.update_raw(self._ohlc4(bar))
        if not self._sma.initialized:
            return False, False, False
        sma_val = float(self._sma.value)
        if sma_val <= 0.0:
            return False, False, False
        ind = (close / sma_val - 1.0) * 100.0
        limit = float(self.config.deviation_limit_pct)
        long_sig = ind < -limit
        short_sig = ind > limit
        exit_sig = ind > -limit and ind < limit
        if not trade:
            return False, False, False
        return long_sig, short_sig, exit_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _reset_legs(self) -> None:
        self._open_legs = 0
        self._leg_qty = None

    def _add_leg(self, side: OrderSide, price: float) -> None:
        if self._open_legs > 0 and self._leg_qty is None:
            return
        quantity = self._leg_qty if self._leg_qty is not None else self._qty(price)
        if quantity is None:
            return
        if self._open_legs == 0:
            self._leg_qty = quantity
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._open_legs += 1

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
        self._sma.reset()
        self._reset_legs()
