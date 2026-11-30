from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class GapPyramidMintickTpslConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    take_profit_ticks: PositiveInt = 10
    stop_loss_ticks: PositiveInt = 10
    max_pyramid_legs: PositiveInt = 100
    notional_fraction: PositiveFloat = 0.3
    warmup_days: PositiveInt = 10


class GapPyramidMintickTpsl(Strategy):
    """Gap and continuation stop entries with mintick brackets and pyramiding.

    FMZ index 5272 (Adaptive-Trailing-Drawdown-Balanced-Trading-Strategy-with-Take-Profit-and-Stop-Loss.md).
    Pine: gap up/down stop entries, trend continuation stops at close, mintick TP/SL
    from average price, pyramiding=100. Source ``period: 10m`` →
    ``1-HOUR-LAST-EXTERNAL`` (Binance has no 10m). Stop triggers approximated on
    bar high/low; ``notional_fraction`` replaces Pine 100% equity per leg.
    Changelog 2026-08-20: refresh net direction between same-bar entry legs; orphan-net leg cap.
    """

    def __init__(self, config: GapPyramidMintickTpslConfig) -> None:
        super().__init__(config)
        if config.notional_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._legs = 0
        self._tick_size = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self._tick_size = self.instrument.price_increment.as_double()
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._snapshot_prev(bar=data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        if self._prev_high is None or self._prev_low is None:
            self._snapshot_prev(bar=bar)
            return

        trade_id = self.config.instrument_id
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_high = self._prev_high
        prev_low = self._prev_low

        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        net_qty = self._net_qty()

        if net_qty != 0.0:
            avg = self._avg_entry()
            if avg is not None:
                direction = -1.0 if is_short else 1.0
                tp = avg + direction * float(self.config.take_profit_ticks) * self._tick_size
                sl = avg - direction * float(self.config.stop_loss_ticks) * self._tick_size
                if is_long and (high >= tp or low <= sl):
                    self.close_all_positions(trade_id, reduce_only=True)
                    self._legs = 0
                    is_long = False
                    net_qty = 0.0
                elif is_short and (low <= tp or high >= sl):
                    self.close_all_positions(trade_id, reduce_only=True)
                    self._legs = 0
                    is_short = False
                    net_qty = 0.0

        up_gap = open_ > prev_high
        dn_gap = open_ < prev_low
        rev_cond = (is_long and dn_gap) or (is_short and up_gap)
        if rev_cond and net_qty != 0.0:
            self.close_all_positions(trade_id, reduce_only=True)
            self._legs = 0
            is_long = is_short = False
            net_qty = 0.0

        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        net_qty = self._net_qty()

        long_stop_hit = False
        short_stop_hit = False

        if up_gap and high >= prev_high and self._can_add(is_long, is_short):
            self._enter(OrderSide.BUY, prev_high)
            long_stop_hit = True
        if dn_gap and low <= prev_low and self._can_add(is_long, is_short):
            self._enter(OrderSide.SELL, prev_low)
            short_stop_hit = True

        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if is_short and open_ > close and low <= close and self._can_add(is_long, is_short):
            self._enter(OrderSide.SELL, close)
            short_stop_hit = True
        if is_long and open_ < close and high >= close and self._can_add(is_long, is_short):
            self._enter(OrderSide.BUY, close)
            long_stop_hit = True

        if not long_stop_hit and not short_stop_hit:
            self._sync_legs()
        self._snapshot_prev(bar=bar)

    def _can_add(self, is_long: bool, is_short: bool) -> bool:
        if self._has_pending():
            return False
        if self._legs >= int(self.config.max_pyramid_legs):
            return False
        net = self._net_qty()
        if net != 0.0 and self._legs == 0:
            return False
        if is_long and is_short:
            return False
        return True

    def _sync_legs(self) -> None:
        if self._net_qty() == 0.0:
            self._legs = 0

    def _net_qty(self) -> float:
        trade_id = self.config.instrument_id
        if self.portfolio.is_net_long(trade_id):
            pos = self.cache.positions_open(instrument_id=trade_id)
            return float(pos[0].quantity) if pos else 0.0
        if self.portfolio.is_net_short(trade_id):
            pos = self.cache.positions_open(instrument_id=trade_id)
            return -float(pos[0].quantity) if pos else 0.0
        return 0.0

    def _avg_entry(self) -> float | None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _snapshot_prev(self, *, bar: Bar) -> None:
        self._prev_high = bar.high.as_double()
        self._prev_low = bar.low.as_double()

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        if account is None:
            return
        balance = account.balance_total(self.instrument.settlement_currency)
        if balance is None:
            return
        raw = balance.as_double() * float(self.config.notional_fraction) / (
            price * float(self.instrument.multiplier)
        )
        try:
            quantity = self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return
        if quantity.as_double() <= 0.0:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._legs += 1

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._prev_high = None
        self._prev_low = None
        self._legs = 0
