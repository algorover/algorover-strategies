from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


class EmacdMonthlyDcaLongConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast: PositiveInt = 50
    ema_slow: PositiveInt = 200
    emacd_signal: PositiveInt = 20
    bars_per_entry: PositiveInt = 720
    entry_notional: PositiveFloat = 1000.0
    warmup_days: PositiveInt = 30


class EmacdMonthlyDcaLong(Strategy):
    """Monthly EMACD histogram recovery DCA long entries.

    FMZ index 4389 (定期追踪低谷均价策略Dollar-Cost-Averaging-After-Downtrend-Strategy.md).
    Pine: every ``24*30`` bars add a DCA slot; long when ``emacd < 0``, ``hist < 0``, and
    ``hist > hist[2]`` where ``emacd = ema50 - ema200`` and ``hist = emacd - ema(emacd,20)``.
    ``strategy.close_all`` on the last bar is handled in ``on_stop``. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``. ``entry_notional`` replaces Pine ``default_qty_value`` cash sizing.
    BHD band plots are display-only.
    """

    def __init__(self, config: EmacdMonthlyDcaLongConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast: float | None = None
        self._ema_slow: float | None = None
        self._emacd_signal: float | None = None
        self._hist: deque[float] = deque(maxlen=3)
        self._bar_count = 0
        self._entry_number = 0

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
            self._advance(data.close.as_double(), trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        entry_signal = self._advance(bar.close.as_double(), trade=True)
        if not entry_signal or self._has_pending():
            return
        self._entry_number += 1
        self._submit_notional(float(self.config.entry_notional), bar.close.as_double())

    def _advance(self, close: float, *, trade: bool) -> bool:
        self._ema_fast = ema_next(self._ema_fast, close, int(self.config.ema_fast))
        self._ema_slow = ema_next(self._ema_slow, close, int(self.config.ema_slow))
        if self._ema_fast is None or self._ema_slow is None:
            return False

        emacd = self._ema_fast - self._ema_slow
        self._emacd_signal = ema_next(self._emacd_signal, emacd, int(self.config.emacd_signal))
        if self._emacd_signal is None:
            return False

        hist = emacd - self._emacd_signal
        hist_lag2 = self._hist[1] if len(self._hist) >= 2 else None
        self._hist.appendleft(hist)

        if not trade:
            return False

        self._bar_count += 1
        interval_ready = self._bar_count > self._entry_number * int(self.config.bars_per_entry)
        downtrend_end = emacd < 0.0 and hist < 0.0 and hist_lag2 is not None and hist > hist_lag2
        return interval_ready and downtrend_end

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_notional(self, notional: float, price: float) -> None:
        assert self.instrument is not None
        raw_qty = notional / (price * float(self.instrument.multiplier))
        try:
            quantity = self.instrument.make_qty(raw_qty, round_down=True)
        except ValueError:
            self.log.warning(f"Quantity below instrument minimum: {raw_qty}")
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema_fast = None
        self._ema_slow = None
        self._emacd_signal = None
        self._hist.clear()
        self._bar_count = 0
        self._entry_number = 0
