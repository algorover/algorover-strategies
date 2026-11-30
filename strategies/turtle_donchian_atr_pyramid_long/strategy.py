from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class TurtleDonchianAtrPyramidLongConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    dc_range: PositiveInt = 30
    atr_length: PositiveInt = 24
    trade_percent: PositiveFloat = 0.01
    add_atr_mult: PositiveFloat = 0.5
    stop_atr_mult: PositiveFloat = 2.0
    warmup_days: PositiveInt = 60


class TurtleDonchianAtrPyramidLong(Strategy):
    """Donchian breakout turtle long with ATR pyramid adds and dual exits.

    FMZ index 4859 (海龟策略btc现货版.md). Executable Python: long entry when close
    exceeds the Donchian upper band computed from highs ``[-DC_range:-2]``; pyramid
    add when close exceeds last entry plus ``0.5*ATR``; exit all when close falls
    below the shorter Donchian low ``[-DC_range/2:-2]`` or below last entry minus
    ``2*ATR``. Source is spot long-only; futures port keeps long-only semantics.
    Source ``period: 1d`` with ``fresh_rete=24`` hours → ``1-DAY-LAST-EXTERNAL``.
  ``trade_percent`` sizes each leg as ``equity * trade_percent / ATR`` coin units.

    Changelog 2026-08-20: initial port from FMZ turtle BTC spot script.
    Changelog 2026-08-20: track pyramid state only after submitted entry; exit
    signals follow portfolio or pending pyramid state.
    """

    def __init__(self, config: TurtleDonchianAtrPyramidLongConfig) -> None:
        super().__init__(config)
        if config.trade_percent > 1.0:
            raise ValueError("trade_percent must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._highs: deque[float] = deque()
        self._lows: deque[float] = deque()
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._last_entry_price: float | None = None
        self._in_position: bool = False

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
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        tracked = is_long or self._in_position
        signals = self._advance(bar, trade=True, in_position=tracked)
        if signals is None or self._has_pending():
            return

        open_sig, add_sig, exit_sig = signals
        close = bar.close.as_double()

        if tracked and exit_sig:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if open_sig or add_sig:
            if self._enter(close):
                self._last_entry_price = close
                self._in_position = True

        if not is_long and not self._has_pending():
            self._in_position = False
            self._last_entry_price = None

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
        in_position: bool = False,
    ) -> tuple[bool, bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._atr.handle_bar(bar)

        dc = int(self.config.dc_range)
        exit_half = dc // 2
        highs = list(self._highs)
        lows = list(self._lows)

        if len(highs) < dc or len(lows) < exit_half + 2 or not self._atr.initialized:
            return None

        entry_upper = max(highs[-dc:-2])
        exit_lower = min(lows[-exit_half:-2])
        atr = float(self._atr.value)
        last_entry = self._last_entry_price

        open_sig = False
        add_sig = False
        exit_sig = False

        if trade:
            if not in_position and close > entry_upper:
                open_sig = True
            elif in_position and last_entry is not None and close > last_entry + float(
                self.config.add_atr_mult
            ) * atr:
                add_sig = True
            if in_position:
                exit_sig = close < exit_lower
                if last_entry is not None:
                    exit_sig = exit_sig or close < (
                        last_entry - float(self.config.stop_atr_mult) * atr
                    )

        return open_sig, add_sig, exit_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        return True

    def _qty(self, price: float):
        assert self.instrument is not None
        if not self._atr.initialized:
            return None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        balance = account.balance_total(self.instrument.settlement_currency) if account else None
        if balance is None:
            return None
        equity = balance.as_double()
        atr = float(self._atr.value)
        if atr <= 0.0:
            return None
        raw = equity * float(self.config.trade_percent) / atr
        try:
            return self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._atr.reset()
        self._last_entry_price = None
        self._in_position = False
