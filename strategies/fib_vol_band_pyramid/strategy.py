from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class FibVolBandPyramidConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    band_scalar: PositiveInt = 12
    basis_length: PositiveInt = 12
    atr_length: PositiveInt = 12
    atr_bias: PositiveFloat = 0.72
    fib1: PositiveFloat = 0.236
    fib2: PositiveFloat = 0.382
    fib3: PositiveFloat = 0.5
    fib4: PositiveFloat = 0.618
    auto_mult: bool = True
    basis_exit: bool = False
    allow_long: bool = True
    allow_short: bool = True
    notional_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 90


class FibVolBandPyramid(Strategy):
    """Fibonacci-scaled volatility bands with per-level pyramid entries.

    FMZ index 3873 (Multi-Layer-Volatility-Band-Trading-Strategy.md / Spider Strategy).
    Pine ``col_input`` defaults override ``stdev``/``ma_len``/``atr_len`` to 12. Bands are
    ``basis ± band_scalar * mult * fib`` where ``mult`` is ATR SMA * bias when
    ``auto_mult`` (default). Each band arm fires once until price reclaims basis, then
    resets. Optional     ``basis_exit`` closes all on ``crossover(close, basis)``. Source
    ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL`` (``basePeriod: 15m`` ignored). Review
    2026-08-17: ``basis_exit`` crossover uses prior-bar basis/close.
    """

    def __init__(self, config: FibVolBandPyramidConfig) -> None:
        super().__init__(config)
        if config.notional_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._basis = SimpleMovingAverage(int(config.basis_length))
        self._tr_sma = SimpleMovingAverage(int(config.atr_length))
        self._closes: deque[float] = deque(maxlen=2)
        self._prev_close: float | None = None
        self._prev_high: float | None = None
        self._prev_basis: float | None = None
        self._lower_acts = [False] * 5
        self._upper_acts = [False] * 5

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
        if self._has_pending():
            return

        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_basis = self._prev_basis
        bands = self._advance(bar, trade=True)
        if bands is None:
            return

        basis, lowers, uppers, low, high = bands

        if self.config.basis_exit and prev_close is not None and prev_basis is not None:
            if prev_close <= prev_basis and close > basis:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                for i in range(5):
                    self._lower_acts[i] = False
                    self._upper_acts[i] = False

        if self.config.allow_long:
            for i, level in enumerate(lowers):
                if not self._lower_acts[i] and close < level:
                    self._enter(OrderSide.BUY, close)
                    self._lower_acts[i] = True
                elif self._lower_acts[i] and low > basis:
                    self._lower_acts[i] = False

        if self.config.allow_short:
            for i, level in enumerate(uppers):
                if not self._upper_acts[i] and close > level:
                    self._enter(OrderSide.SELL, close)
                    self._upper_acts[i] = True
                elif self._upper_acts[i] and high < basis:
                    self._upper_acts[i] = False

    def _true_range(self, high: float, low: float, close: float) -> float:
        if self._prev_close is None:
            return high - low
        return max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[float, list[float], list[float], float, float] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        tr = self._true_range(high, low, close)
        self._basis.update_raw(close)
        self._tr_sma.update_raw(tr)

        if not self._basis.initialized or not self._tr_sma.initialized:
            self._prev_close = close
            self._prev_high = high
            self._prev_basis = None
            return None

        basis = float(self._basis.value)
        mult = float(self._tr_sma.value) * float(self.config.atr_bias) if self.config.auto_mult else 2.3
        scalar = float(self.config.band_scalar) * mult
        fibs = [1.0, float(self.config.fib1), float(self.config.fib2), float(self.config.fib3), float(self.config.fib4)]
        lowers = [basis - scalar * f for f in fibs]
        uppers = [basis + scalar * f for f in fibs]

        self._prev_basis = basis
        self._prev_close = close
        self._prev_high = high
        if not trade:
            return basis, lowers, uppers, low, high
        return basis, lowers, uppers, low, high

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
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
        self._basis.reset()
        self._tr_sma.reset()
        self._closes.clear()
        self._prev_close = None
        self._prev_high = None
        self._prev_basis = None
        self._lower_acts = [False] * 5
        self._upper_acts = [False] * 5
