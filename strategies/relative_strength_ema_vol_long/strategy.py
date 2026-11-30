from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _derive_bar_type(instrument_id: InstrumentId, template: BarType) -> BarType:
    template_str = str(template)
    prefix = f"{template.instrument_id}-"
    if not template_str.startswith(prefix):
        raise ValueError(f"Unexpected bar type template: {template_str}")
    return BarType.from_str(f"{instrument_id}-{template_str[len(prefix):]}")


class RelativeStrengthEmaVolLongConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    comparative_instrument_id: InstrumentId
    bar_type: BarType
    rs_period: PositiveInt = 50
    slow_ema_period: PositiveInt = 150
    fast_ema_period: PositiveInt = 50
    fastest_ema_period: PositiveInt = 20
    volume_ma_period: PositiveInt = 20
    volume_multiplier: PositiveFloat = 1.5
    highest_lookback: PositiveInt = 365
    fast_exit_pct: PositiveFloat = 5.0
    open_exit_pct: PositiveFloat = 10.0
    notional_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 7


class RelativeStrengthEmaVolLong(Strategy):
    """Relative-strength and EMA stack long with volume and range filters.

    FMZ index 3157 (Stan-The-Man-An-Advanced-Stock-Trading-Strategy-Based-on-Dual-Moving-Average-and-Volatility.md).
    Executable Pine: buy when close exceeds EMA(150) with positive RS vs comparative symbol,
    volume above 1.5× SMA(20), and close above prior 365-bar high; alternate buy on close above
    EMA(50) with volume filter. Exits when close drops 5% below EMA(50) or 10% below bar open.
    Comparative symbol defaults to ETH on BTC perps. Source ``period: 1m`` → ``1-MINUTE-LAST-EXTERNAL``.
    ``notional_fraction`` replaces Pine qty. Unused ``fastestEMA`` and ``monitorStrategy`` plots omitted.
    2026-08-13: append comparative close only when processing base bar (fix double-count).
    """

    def __init__(self, config: RelativeStrengthEmaVolLongConfig) -> None:
        super().__init__(config)
        if config.notional_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.comparative_instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.comparative_bar_type = _derive_bar_type(
            config.comparative_instrument_id,
            config.bar_type,
        )
        self._slow_ema = ExponentialMovingAverage(int(config.slow_ema_period))
        self._fast_ema = ExponentialMovingAverage(int(config.fast_ema_period))
        self._volume_ma = SimpleMovingAverage(int(config.volume_ma_period))
        self._base_closes: deque[float] = deque(maxlen=int(config.rs_period) + 1)
        self._comp_closes: deque[float] = deque(maxlen=int(config.rs_period) + 1)
        self._highs: deque[float] = deque(maxlen=int(config.highest_lookback))
        self._pending_comp_bar: Bar | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.comparative_instrument = self.cache.instrument(self.config.comparative_instrument_id)
        if self.instrument is None or self.comparative_instrument is None:
            self.log.error("Instrument unavailable for relative-strength strategy")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.comparative_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.comparative_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            if data.bar_type == self.signal_bar_type:
                self._stash_comp_bar()
                self._advance_base(data, trade=False)
            elif data.bar_type == self.comparative_bar_type:
                self._pending_comp_bar = data

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.comparative_bar_type:
            self._pending_comp_bar = bar
            return
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        self._stash_comp_bar()
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        volume = max(bar.volume.as_double(), 0.0)
        buy1, buy2, sell1, sell2 = self._advance_base(bar, trade=True)
        if self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long and (sell1 or sell2):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False

        if (buy1 or buy2) and not is_long:
            self._enter(close)

    def _stash_comp_bar(self) -> None:
        if self._pending_comp_bar is not None:
            self._advance_comp(self._pending_comp_bar.close.as_double())
            self._pending_comp_bar = None

    def _relative_strength(self) -> float | None:
        if len(self._base_closes) <= int(self.config.rs_period):
            return None
        if len(self._comp_closes) <= int(self.config.rs_period):
            return None
        base_now = self._base_closes[-1]
        base_lag = self._base_closes[0]
        comp_now = self._comp_closes[-1]
        comp_lag = self._comp_closes[0]
        if base_lag <= 0.0 or comp_lag <= 0.0 or comp_now <= 0.0:
            return None
        return (base_now / base_lag) / (comp_now / comp_lag) - 1.0

    def _advance_comp(self, close: float) -> None:
        self._comp_closes.append(close)

    def _advance_base(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool]:
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        volume = max(bar.volume.as_double(), 0.0)
        prev_high = max(self._highs) if self._highs else None
        self._highs.append(high)
        self._base_closes.append(close)
        self._slow_ema.update_raw(close)
        self._fast_ema.update_raw(close)
        self._volume_ma.update_raw(volume)

        buy1 = buy2 = sell1 = sell2 = False
        if trade and self._slow_ema.initialized and self._fast_ema.initialized and self._volume_ma.initialized:
            slow_val = float(self._slow_ema.value)
            fast_val = float(self._fast_ema.value)
            vol_ma = float(self._volume_ma.value)
            vol_ok = volume > vol_ma * float(self.config.volume_multiplier)
            rs = self._relative_strength()
            h1 = prev_high if prev_high is not None else high
            buy1 = close > slow_val and rs is not None and rs > 0.0 and vol_ok and close > h1
            buy2 = close > fast_val and vol_ok
            sell1 = close < fast_val * (1.0 - float(self.config.fast_exit_pct) / 100.0)
            sell2 = close < open_ * (1.0 - float(self.config.open_exit_pct) / 100.0)
        return buy1, buy2, sell1, sell2

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.BUY,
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
        self.unsubscribe_bars(self.comparative_bar_type)

    def on_reset(self) -> None:
        self._slow_ema.reset()
        self._fast_ema.reset()
        self._volume_ma.reset()
        self._base_closes.clear()
        self._comp_closes.clear()
        self._highs.clear()
        self._pending_comp_bar = None
