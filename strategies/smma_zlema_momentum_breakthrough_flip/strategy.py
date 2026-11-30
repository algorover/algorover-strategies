from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _PineSmma:
    def __init__(self, length: int) -> None:
        self._length = length
        self._seed: list[float] = []
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, src: float) -> float | None:
        if self.value is None:
            self._seed.append(src)
            if len(self._seed) < self._length:
                return None
            self.value = sum(self._seed) / self._length
            self._seed.clear()
            return self.value
        self.value = (self.value * (self._length - 1) + src) / self._length
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class _ZeroLagEma:
    def __init__(self, length: int) -> None:
        self._ema1 = ExponentialMovingAverage(length)
        self._ema2 = ExponentialMovingAverage(length)

    @property
    def initialized(self) -> bool:
        return self._ema1.initialized and self._ema2.initialized

    def update(self, src: float) -> float | None:
        self._ema1.update_raw(src)
        if not self._ema1.initialized:
            return None
        self._ema2.update_raw(self._ema1.value)
        if not self._ema2.initialized:
            return None
        return self._ema1.value + (self._ema1.value - self._ema2.value)

    def reset(self) -> None:
        self._ema1.reset()
        self._ema2.reset()


class SmmaZlemaMomentumBreakthroughFlipConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    smma_src_length: PositiveInt = 1
    zlema_length: PositiveInt = 14
    smma_high_length: PositiveInt = 14
    smma_low_length: PositiveInt = 14
    use_fixed_contract_qty: bool = True
    notional_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 30


class SmmaZlemaMomentumBreakthroughFlip(Strategy):
    """SMMA/ZLEMA multi-cross momentum breakthrough flip.

    FMZ index 5232 (Adaptive-Multi-MA-Momentum-Breakthrough-Trading-Strategy.md).
    Four long and four short ``strategy.order(..., qty=1)`` entry branches; close
    alert branches are not wired to Pine orders. Opposite entry flips via netting.
    Pine ``default_qty_value=1`` → ``instrument.min_quantity``. Source ``period: 1d``
    → ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: SmmaZlemaMomentumBreakthroughFlipConfig) -> None:
        super().__init__(config)
        if config.notional_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._src = _PineSmma(int(config.smma_src_length))
        self._hi = _PineSmma(int(config.smma_high_length))
        self._lo = _PineSmma(int(config.smma_low_length))
        self._mi = _ZeroLagEma(int(config.zlema_length))
        self._prev_src: float | None = None
        self._prev_hi: float | None = None
        self._prev_lo: float | None = None
        self._prev_mi: float | None = None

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
        signals = self._advance(bar, trade=True)
        if signals is None:
            return
        long_sig, short_sig = signals
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        close = bar.close.as_double()
        if long_sig and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
        elif short_sig and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool):
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        hlc3 = (high + low + close) / 3.0
        prior_src = self._prev_src
        prior_hi = self._prev_hi
        prior_lo = self._prev_lo
        prior_mi = self._prev_mi
        src = self._src.update(hlc3)
        hi = self._hi.update(high)
        lo = self._lo.update(low)
        mi = self._mi.update(src) if src is not None else None
        if src is None or hi is None or lo is None or mi is None:
            if src is not None:
                self._prev_src = src
            if hi is not None:
                self._prev_hi = hi
            if lo is not None:
                self._prev_lo = lo
            if mi is not None:
                self._prev_mi = mi
            return None
        long_sig = short_sig = False
        if prior_src is not None and prior_hi is not None and prior_lo is not None and prior_mi is not None:
            long_sig = (
                (prior_src <= prior_mi and src > mi and src < lo and mi < lo)
                or (prior_src <= prior_lo and src > lo and mi < lo)
                or (prior_src <= prior_hi and src > hi and mi < hi)
                or (prior_src <= prior_mi and src > mi and src > hi and mi > hi)
            )
            short_sig = (
                (prior_src >= prior_mi and src < mi and src > hi and mi > hi)
                or (prior_src >= prior_hi and src < hi and mi > hi)
                or (prior_src >= prior_lo and src < lo and mi > lo)
                or (prior_src >= prior_mi and src < mi and src < lo and mi < lo)
            )
        self._prev_src = src
        self._prev_hi = hi
        self._prev_lo = lo
        self._prev_mi = mi
        if not trade:
            return None
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        assert self.instrument is not None
        if self.config.use_fixed_contract_qty:
            quantity = self.instrument.min_quantity
        else:
            if price <= 0.0:
                return
            account = self.cache.account_for_venue(self.config.instrument_id.venue)
            balance = account.balance_total(self.instrument.settlement_currency) if account else None
            if balance is None:
                return
            raw = balance.as_double() * self.config.notional_fraction / (
                price * float(self.instrument.multiplier)
            )
            try:
                quantity = self.instrument.make_qty(raw, round_down=True)
            except ValueError:
                return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._src.reset()
        self._hi.reset()
        self._lo.reset()
        self._mi.reset()
        self._prev_src = None
        self._prev_hi = None
        self._prev_lo = None
        self._prev_mi = None
