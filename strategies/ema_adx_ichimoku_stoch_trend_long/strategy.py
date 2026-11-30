from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema-adx-ichimoku-stoch-trend-long"


class _SmaDeque:
    def __init__(self, length: int) -> None:
        self._values: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    def update(self, src: float) -> float | None:
        self._values.append(src)
        if len(self._values) < self._values.maxlen:
            return None
        self.value = sum(self._values) / len(self._values)
        return self.value


class EmaAdxIchimokuStochTrendLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_short: PositiveInt = 50
    ema_long: PositiveInt = 200
    adx_length: PositiveInt = 14
    adx_threshold: PositiveInt = 25
    tenkan_len: PositiveInt = 9
    kijun_len: PositiveInt = 26
    senkou_b_len: PositiveInt = 52
    stoch_length: PositiveInt = 14
    stoch_smooth: PositiveInt = 3
    stoch_oversold: PositiveFloat = 20.0
    warmup_days: PositiveInt = 120
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class EmaAdxIchimokuStochTrendLong(Strategy):
    """EMA stack, SMA-ADX, Ichimoku span and stochastic oversold long.

    FMZ index 3998 (Multi-Indicator-Trend-Following-and-Volatility-Breakout-Strategy.md).
    Long when price above EMA50>EMA200, ADX>25, close above Senkou span A and stoch K<20.
    Close on bearish mirror (no short entry). Time filter omitted (Pine hardcoded true).
    Source ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``.
    2026-08-18 review: use raw ``ta.stoch`` %K for signals (Pine buy/sell use ``k``, not ``ta.sma(k,3)``).

    Managed runtime contract: one long netting position. Openings are sized by
    the shared capital-fraction decision against the Runtime exposure snapshot
    and only when flat with no working orders. A percent stop from the actual
    average fill (``stop_loss_pct``, checked on completed bars) cancels orders
    and latches reduce-only closes until actually flat; it is a migration-added
    loss exit because the source only exits on the bearish mirror signal.
    """

    def __init__(self, config: EmaAdxIchimokuStochTrendLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.0 < config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in (0, 100)")
        self._exit_pending = False
        self._pending_reversal = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_short = ExponentialMovingAverage(int(config.ema_short))
        self._ema_long = ExponentialMovingAverage(int(config.ema_long))
        self._dm_plus = _SmaDeque(int(config.adx_length))
        self._dm_minus = _SmaDeque(int(config.adx_length))
        self._tr = _SmaDeque(int(config.adx_length))
        self._dx = _SmaDeque(int(config.adx_length))
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        tenkan = int(config.tenkan_len)
        kijun = int(config.kijun_len)
        senkou_b = int(config.senkou_b_len)
        self._tenkan_highs: deque[float] = deque(maxlen=tenkan)
        self._tenkan_lows: deque[float] = deque(maxlen=tenkan)
        self._kijun_highs: deque[float] = deque(maxlen=kijun)
        self._kijun_lows: deque[float] = deque(maxlen=kijun)
        self._senkou_b_highs: deque[float] = deque(maxlen=senkou_b)
        self._senkou_b_lows: deque[float] = deque(maxlen=senkou_b)
        stoch_len = int(config.stoch_length)
        self._stoch_highs: deque[float] = deque(maxlen=stoch_len)
        self._stoch_lows: deque[float] = deque(maxlen=stoch_len)
        self._stoch_closes: deque[float] = deque(maxlen=stoch_len)
        self._adx_val = 0.0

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
        signals = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        if self._exit_pending or self._stop_breached(bar):
            self._run_exit_latch(is_long, False)
            return
        if signals is None:
            return
        buy_sig, sell_sig = signals
        if sell_sig and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
        if buy_sig and not is_long:
            if self._has_pending() or self._open_positions():
                return
            self._enter(bar.close.as_double())

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        self._ema_short.update_raw(close)
        self._ema_long.update_raw(close)

        if self._prev_high is not None and self._prev_low is not None and self._prev_close is not None:
            dm_plus = max(high - self._prev_high, 0.0)
            dm_minus = max(self._prev_low - low, 0.0)
            tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
            plus14 = self._dm_plus.update(dm_plus)
            minus14 = self._dm_minus.update(dm_minus)
            tr14 = self._tr.update(tr)
            if plus14 is not None and minus14 is not None and tr14 is not None and tr14 > 0.0:
                di_plus = (plus14 / tr14) * 100.0
                di_minus = (minus14 / tr14) * 100.0
                denom = di_plus + di_minus
                dx = abs(di_plus - di_minus) / (1.0 if denom == 0.0 else denom) * 100.0
                adx_sma = self._dx.update(dx)
                if adx_sma is not None:
                    self._adx_val = adx_sma

        self._prev_high, self._prev_low, self._prev_close = high, low, close

        self._tenkan_highs.append(high)
        self._tenkan_lows.append(low)
        self._kijun_highs.append(high)
        self._kijun_lows.append(low)
        self._senkou_b_highs.append(high)
        self._senkou_b_lows.append(low)

        senkou_a = senkou_b = None
        if (
            len(self._tenkan_highs) >= int(self.config.tenkan_len)
            and len(self._kijun_highs) >= int(self.config.kijun_len)
            and len(self._senkou_b_highs) >= int(self.config.senkou_b_len)
        ):
            tenkan = (max(self._tenkan_highs) + min(self._tenkan_lows)) / 2.0
            kijun = (max(self._kijun_highs) + min(self._kijun_lows)) / 2.0
            senkou_a = (tenkan + kijun) / 2.0
            senkou_b = (max(self._senkou_b_highs) + min(self._senkou_b_lows)) / 2.0

        self._stoch_highs.append(high)
        self._stoch_lows.append(low)
        self._stoch_closes.append(close)
        k_val = None
        if len(self._stoch_closes) >= int(self.config.stoch_length):
            hh = max(self._stoch_highs)
            ll = min(self._stoch_lows)
            k_val = 0.0 if hh == ll else 100.0 * (close - ll) / (hh - ll)

        buy_sig = sell_sig = False
        if (
            trade
            and self._ema_short.initialized
            and self._ema_long.initialized
            and senkou_a is not None
            and senkou_b is not None
            and k_val is not None
        ):
            ema_short_val = float(self._ema_short.value)
            ema_long_val = float(self._ema_long.value)
            buy_sig = (
                close > ema_short_val
                and ema_short_val > ema_long_val
                and self._adx_val > float(self.config.adx_threshold)
                and close > senkou_a
                and k_val < float(self.config.stoch_oversold)
            )
            sell_sig = (
                close < ema_short_val
                and ema_short_val < ema_long_val
                and self._adx_val > float(self.config.adx_threshold)
                and close < senkou_b
                and k_val > 80.0
            )

        if (
            not self._ema_short.initialized
            or not self._ema_long.initialized
            or senkou_a is None
            or k_val is None
        ):
            return None
        return buy_sig, sell_sig

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)) + list(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _has_pending(self) -> bool:
        return bool(self._open_orders())

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _stop_breached(self, bar: Bar) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        pct = float(self.config.stop_loss_pct)
        for position in self._open_positions():
            average = float(position.avg_px_open)
            if average <= 0.0:
                continue
            if position.is_long and bar.low.as_double() * 100.0 <= average * (100.0 - pct):
                return True
            if position.is_short and bar.high.as_double() * 100.0 >= average * (100.0 + pct):
                return True
        return False

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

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

    def _qty(self, price: float) -> Quantity | None:
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema_short.reset()
        self._ema_long.reset()
        self._dm_plus = _SmaDeque(int(self.config.adx_length))
        self._dm_minus = _SmaDeque(int(self.config.adx_length))
        self._tr = _SmaDeque(int(self.config.adx_length))
        self._dx = _SmaDeque(int(self.config.adx_length))
        self._prev_high = None
        self._prev_low = None
        self._prev_close = None
        self._tenkan_highs.clear()
        self._tenkan_lows.clear()
        self._kijun_highs.clear()
        self._kijun_lows.clear()
        self._senkou_b_highs.clear()
        self._senkou_b_lows.clear()
        self._stoch_highs.clear()
        self._stoch_lows.clear()
        self._stoch_closes.clear()
        self._adx_val = 0.0
        self._exit_pending = False
