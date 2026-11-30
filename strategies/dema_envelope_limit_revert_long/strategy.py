from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _Rma:
    """Pine ``rma`` / Wilder smoothing with SMA seed."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._sma = SimpleMovingAverage(period)
        self._value: float | None = None

    def update(self, value: float) -> float | None:
        if self._value is None:
            self._sma.update_raw(value)
            if not self._sma.initialized:
                return None
            self._value = float(self._sma.value)
            return self._value
        n = float(self._period)
        self._value = (self._value * (n - 1.0) + value) / n
        return self._value

    @property
    def initialized(self) -> bool:
        return self._value is not None

    def reset(self) -> None:
        self._sma.reset()
        self._value = None


class _Dema:
    def __init__(self, period: int) -> None:
        self._ema1 = ExponentialMovingAverage(period)
        self._ema2 = ExponentialMovingAverage(period)

    def update(self, value: float) -> float | None:
        self._ema1.update_raw(value)
        if not self._ema1.initialized:
            return None
        self._ema2.update_raw(float(self._ema1.value))
        if not self._ema2.initialized:
            return None
        return 2.0 * float(self._ema1.value) - float(self._ema2.value)

    @property
    def initialized(self) -> bool:
        return self._ema2.initialized

    def reset(self) -> None:
        self._ema1.reset()
        self._ema2.reset()


class DemaEnvelopeLimitRevertLongConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_window: PositiveInt = 5
    ma_type: str = "4. DEMA"
    envelope_step: PositiveFloat = 0.05
    envelope_count: PositiveInt = 5
    use_longs: bool = True
    use_shorts: bool = False
    notional_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 15


class DemaEnvelopeLimitRevertLong(Strategy):
    """DEMA envelope limit-grid mean reversion; flatten at the MA.

    FMZ index 4596 (均值回归包络均线策略Mean-Reversion-Envelope-Moving-Average-Strategy.md).
    Executable Pine: MA (default DEMA window 5) with ``envelope_count`` bands at
    ``envelope_step`` (5%) steps. Default ``use_longs=true``, ``use_shorts=false``.
    Long limits at ``ma * (1 - step * n)``; flatten via ``strategy.exit`` limit at
    ``ma_base``. Pine chained-if ``ma_funct()`` only returns DEMA correctly; this
    port implements SMA/EMA/RMA/DEMA as the input options intend. Limit fills are
    approximated with bar low/high touches (market). Each filled band uses
    ``notional_fraction / envelope_count``. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. Same-bar envelope-touch and MA-touch: MA exit is
    processed first so a spanning bar does not open a scratch.
    """

    def __init__(self, config: DemaEnvelopeLimitRevertLongConfig) -> None:
        super().__init__(config)
        if config.notional_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        if int(config.envelope_count) > 5:
            raise ValueError("envelope_count must be <= 5")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        period = int(config.ma_window)
        self._sma = SimpleMovingAverage(period)
        self._ema = ExponentialMovingAverage(period)
        self._rma = _Rma(period)
        self._dema = _Dema(period)
        self._long_filled = 0
        self._short_filled = 0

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
        ma = self._advance(bar, trade=True)
        if ma is None:
            return
        low = bar.low.as_double()
        high = bar.high.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long and high >= ma:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._long_filled = 0
            is_long = False
        if is_short and low <= ma:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._short_filled = 0
            is_short = False
        if self._has_pending():
            return
        count = int(self.config.envelope_count)
        step = float(self.config.envelope_step)
        leg_frac = float(self.config.notional_fraction) / float(count)
        if self.config.use_longs and not is_short:
            for level in range(1, count + 1):
                if self._long_filled >= level:
                    continue
                band = ma * (1.0 - step * level)
                if low <= band:
                    self._enter(OrderSide.BUY, close, leg_frac)
                    self._long_filled = level
        if self.config.use_shorts and not is_long and not self.portfolio.is_net_long(
            self.config.instrument_id
        ):
            for level in range(1, count + 1):
                if self._short_filled >= level:
                    continue
                band = ma * (1.0 + step * level)
                if high >= band:
                    self._enter(OrderSide.SELL, close, leg_frac)
                    self._short_filled = level

    def _advance(self, bar: Bar, *, trade: bool) -> float | None:
        src = bar.close.as_double()
        ma_type = str(self.config.ma_type)
        ma: float | None
        if ma_type.startswith("1."):
            self._sma.update_raw(src)
            ma = float(self._sma.value) if self._sma.initialized else None
        elif ma_type.startswith("2."):
            self._ema.update_raw(src)
            ma = float(self._ema.value) if self._ema.initialized else None
        elif ma_type.startswith("3."):
            ma = self._rma.update(src)
        else:
            ma = self._dema.update(src)
        if not trade:
            return None
        return ma

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, frac: float) -> None:
        quantity = self._qty(price, frac)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float, frac: float):
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        balance = account.balance_total(self.instrument.settlement_currency) if account else None
        if balance is None:
            return None
        raw = balance.as_double() * frac / (price * float(self.instrument.multiplier))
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
        self._ema.reset()
        self._rma.reset()
        self._dema.reset()
        self._long_filled = 0
        self._short_filled = 0
