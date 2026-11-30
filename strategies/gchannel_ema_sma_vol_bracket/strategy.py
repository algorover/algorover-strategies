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
from nautilus_trader.indicators import (
    AverageTrueRange,
    ExponentialMovingAverage,
    MovingAverageType,
    RelativeStrengthIndex,
    SimpleMovingAverage,
)
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "gchannel-ema-sma-vol-bracket"


class _WilderRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value = 0.0
        self._pending: list[float] = []
        self._ready = False

    def update(self, src: float) -> float | None:
        if not self._ready:
            self._pending.append(src)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            self._ready = True
            return self.value
        self.value = ((self.length - 1) * self.value + src) / self.length
        return self.value

    def reset(self) -> None:
        self.value = 0.0
        self._pending.clear()
        self._ready = False


class GchannelEmaSmaVolBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast: PositiveInt = 20
    ema_slow: PositiveInt = 50
    sma_fast: PositiveInt = 14
    sma_mid: PositiveInt = 28
    sma_short: PositiveInt = 10
    sma_long: PositiveInt = 20
    sma_trend: PositiveInt = 50
    atr_length: PositiveInt = 14
    adx_ema_period: PositiveInt = 14
    adx_sma_period: PositiveInt = 14
    volume_sma_period: PositiveInt = 20
    volume_entry_mult: PositiveFloat = 1.3
    volume_exit_mult: PositiveFloat = 0.5
    atr_stop_mult: PositiveFloat = 2.0
    atr_tp_mult: PositiveFloat = 4.0
    rsi_period: PositiveInt = 14
    rsi_long_exit: PositiveFloat = 75.0
    rsi_short_exit: PositiveFloat = 25.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class GchannelEmaSmaVolBracket(Strategy):
    """Six-factor G-Channel trend filter with ATR brackets and RSI/volume exits.

    FMZ index 3839 (多因子趋势追踪动态风险管理股票交易策略). Long when EMA20>EMA50,
    SMA14>28, SMA10>20, EMA(RMA(ATR))>SMA of that series, volume above SMA×1.3,
    and close>SMA50; mirrored short. Entry sets ATR×2 stop / ATR×4 target; RSI
    75/25 and low-volume exits close positions. Source ``period: 1d`` on
    ``1-DAY-LAST-EXTERNAL``. Managed ``order_fraction`` replaces Pine 10% equity.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. A reversal (or an RSI/volume exit followed by an entry)
    closes the open position reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. The source ATR
    stop is the loss exit; an open position without recorded brackets (restart) gets them
    rebuilt from the actual average entry price and the current ATR, or is closed when
    that is impossible. Bracket exits latch (cancel open orders, keep closing) until flat
    with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    bracket rebuild on restart and exit latch.
    """

    def __init__(self, config: GchannelEmaSmaVolBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.atr_stop_mult < 0.1:
            raise ValueError("atr_stop_mult must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow))
        self._sma_fast = SimpleMovingAverage(int(config.sma_fast))
        self._sma_mid = SimpleMovingAverage(int(config.sma_mid))
        self._sma_short = SimpleMovingAverage(int(config.sma_short))
        self._sma_long = SimpleMovingAverage(int(config.sma_long))
        self._sma_trend = SimpleMovingAverage(int(config.sma_trend))
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._atr_rma = _WilderRma(int(config.atr_length))
        self._adx_ema = ExponentialMovingAverage(int(config.adx_ema_period))
        self._adx_hist: deque[float] = deque(maxlen=int(config.adx_sma_period))
        self._vol_sma = SimpleMovingAverage(int(config.volume_sma_period))
        self._rsi = RelativeStrengthIndex(
            int(config.rsi_period),
            ma_type=MovingAverageType.WILDER,
        )
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None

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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        signals = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long or is_short:
            self._ensure_brackets(long=is_long)
        elif not self._has_pending():
            self._clear_brackets()
        if self._exit_pending or (
            (is_long or is_short) and self._bracket_hit(long=is_long, high=high, low=low)
        ):
            self._clear_brackets()
            if self._latch_exit():
                return
            is_long = is_short = False
        if signals is None:
            return
        long_sig, short_sig, rsi_exit_long, rsi_exit_short, vol_exit, atr_val = signals
        close = bar.close.as_double()
        pending = self._has_pending()
        side: OrderSide | None = None
        # An entry whose own RSI/volume exit fires on the same bar is not opened.
        if long_sig and not pending and not is_long and not (rsi_exit_long or vol_exit):
            side = OrderSide.BUY
        elif short_sig and not pending and not is_short and not (rsi_exit_short or vol_exit):
            side = OrderSide.SELL
        exit_now = (is_long and (rsi_exit_long or vol_exit)) or (
            is_short and (rsi_exit_short or vol_exit)
        )
        if exit_now or (side is not None and (is_long or is_short)):
            # Close first; any entry opens only once on_position_closed proves flat.
            self._clear_brackets()
            self._deferred_entry = (side, close, atr_val) if side is not None else None
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if side is not None:
            self._open(side, close, atr_val)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, atr_val = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price, atr_val)

    def _open(self, side: OrderSide, price: float, atr_val: float) -> None:
        self._enter(side, price)
        self._set_brackets(entry=price, atr=atr_val, long=side == OrderSide.BUY)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _ensure_brackets(self, *, long: bool) -> None:
        """Rebuild missing brackets (restart) from the actual average fill, else exit."""
        if self._stop_price > 0.0:
            return
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        entry = float(positions[0].avg_px_open) if positions else 0.0
        if entry > 0.0 and self._atr.initialized:
            self._set_brackets(entry=entry, atr=float(self._atr.value), long=long)
        if self._stop_price <= 0.0:
            # No safe stop can be derived: close rather than hold unprotected.
            self._exit_pending = True

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, bool, bool, bool, float] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        self._sma_fast.update_raw(close)
        self._sma_mid.update_raw(close)
        self._sma_short.update_raw(close)
        self._sma_long.update_raw(close)
        self._sma_trend.update_raw(close)
        self._atr.handle_bar(bar)
        self._vol_sma.update_raw(volume)
        self._rsi.update_raw(close)
        atr_r = self._atr_rma.update(self._atr.value) if self._atr.initialized else None
        adx_proxy: float | None = None
        if atr_r is not None:
            self._adx_ema.update_raw(atr_r)
            if self._adx_ema.initialized:
                adx_proxy = float(self._adx_ema.value)
                self._adx_hist.append(adx_proxy)
        if not (
            self._ema_fast.initialized
            and self._ema_slow.initialized
            and self._sma_fast.initialized
            and self._sma_mid.initialized
            and self._sma_short.initialized
            and self._sma_long.initialized
            and self._sma_trend.initialized
            and self._atr.initialized
            and self._vol_sma.initialized
            and self._rsi.initialized
            and adx_proxy is not None
            and len(self._adx_hist) >= int(self.config.adx_sma_period)
        ):
            return None
        adx_ma = sum(self._adx_hist) / len(self._adx_hist)
        adx_confirmed = adx_proxy > adx_ma
        g_channel = self._ema_fast.value > self._ema_slow.value
        fvma = self._sma_fast.value > self._sma_mid.value
        coral = self._sma_short.value > self._sma_long.value
        vol_confirm = volume > self._vol_sma.value * float(self.config.volume_entry_mult)
        price_above = close > self._sma_trend.value
        long_sig = g_channel and fvma and coral and adx_confirmed and vol_confirm and price_above
        short_sig = (
            not g_channel
            and not fvma
            and not coral
            and adx_confirmed
            and vol_confirm
            and close < self._sma_trend.value
        )
        rsi_exit_long = self._rsi.value > float(self.config.rsi_long_exit)
        rsi_exit_short = self._rsi.value < float(self.config.rsi_short_exit)
        vol_exit = volume < self._vol_sma.value * float(self.config.volume_exit_mult)
        if not trade:
            return False, False, False, False, False, 0.0
        return long_sig, short_sig, rsi_exit_long, rsi_exit_short, vol_exit, float(self._atr.value)

    def _set_brackets(self, *, entry: float, atr: float, long: bool) -> None:
        sl = atr * float(self.config.atr_stop_mult)
        tp = atr * float(self.config.atr_tp_mult)
        if long:
            self._stop_price = entry - sl
            self._take_profit_price = entry + tp
        else:
            self._stop_price = entry + sl
            self._take_profit_price = entry - tp

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        # The stop stays live even when a short target would be at or below zero.
        stop, target = self._stop_price, self._take_profit_price
        if long:
            return (stop > 0.0 and low <= stop) or (target > 0.0 and high >= target)
        return (stop > 0.0 and high >= stop) or (target > 0.0 and low <= target)

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )

    def _qty(self, price: float):
        """Size an opening from the Runtime snapshot; never assume zero exposure."""
        instrument = self.instrument
        assert instrument is not None
        config = self.config
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [config.instrument_id], fallback_price=price,
            )
            decision = capital_fraction_decision(
                initial_capital=config.initial_capital,
                leverage=config.leverage,
                order_fraction=config.order_fraction,
                max_total_exposure_fraction=config.max_total_exposure_fraction,
                max_equivalent_leverage=config.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(instrument.multiplier),
                min_quantity=(
                    float(instrument.min_quantity) if instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(instrument.min_notional) if instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(config.instrument_id),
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
        self._exit_pending = False
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._ema_fast.reset()
        self._ema_slow.reset()
        self._sma_fast.reset()
        self._sma_mid.reset()
        self._sma_short.reset()
        self._sma_long.reset()
        self._sma_trend.reset()
        self._atr.reset()
        self._atr_rma.reset()
        self._adx_ema.reset()
        self._adx_hist.clear()
        self._vol_sma.reset()
        self._rsi.reset()
        self._stop_price = 0.0
        self._take_profit_price = 0.0
