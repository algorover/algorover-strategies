from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "vol-change-band-bracket-flip"


def _pine_sma(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    return sum(window) / length


def _pine_stdev(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    mean = sum(window) / length
    var = sum((x - mean) ** 2 for x in window) / length
    return var**0.5


class VolChangeBandBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_length: PositiveInt = 7
    inner_band_mult: PositiveFloat = 1.0
    outer_band_mult: PositiveFloat = 2.0
    sma_filter_length: PositiveInt = 50
    range_lookback: PositiveInt = 7
    profit_risk_mult: PositiveFloat = 1.15
    loss_risk_mult: PositiveFloat = 0.65
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 60


class VolChangeBandBracketFlip(Strategy):
    """Volatility-of-change band pullback with range brackets.

    FMZ index 4805 (比特币波动带反转策略Bitcoin-Volatility-Band-Reversion-Strategy.md).
    ``CandleChange = (close - close[1]) / close * 100``; inner/outer stdev bands on its
    SMA; long when change pierces lower inner band in uptrend (SMA50 + 7-bar low
    filters), short on upper pierce in downtrend; bracket TP/SL from 7-bar range.
    Source ``period: 4h`` → ``4-HOUR-LAST-EXTERNAL``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). The
    range-bracket stop is the loss exit: a hit, or a position with no recorded bracket
    (e.g. after a restart, since the range at entry cannot be rebuilt), cancels orders and
    latches reduce-only closes until flat with nothing pending. A reversal closes
    reduce-only first and opens the new side only in ``on_position_closed`` once the
    account is flat with no pending orders.
    """

    def __init__(self, config: VolChangeBandBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if config.loss_risk_mult < 0.01:
            raise ValueError("loss_risk_mult must be >= 0.01")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        hist = max(int(config.ma_length), int(config.sma_filter_length), int(config.range_lookback)) + 3
        self._closes: deque[float] = deque(maxlen=hist)
        self._highs: deque[float] = deque(maxlen=hist)
        self._lows: deque[float] = deque(maxlen=hist)
        self._candle_changes: deque[float] = deque(maxlen=hist)
        self._prev_close: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        state = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short

        stop_hit = in_position and self._stop_hit(high=high, low=low, is_long=is_long)
        if self._exit_pending or stop_hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if in_position and self._take_profit_hit(high=high, low=low, is_long=is_long):
            # The close order is pending, so the source never entered on this bar.
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_brackets()
            return

        if state is None or self._has_pending():
            return
        close = bar.close.as_double()
        long_sig, short_sig, risk = state

        side = None
        if is_long and short_sig:
            side = OrderSide.SELL
        elif is_short and long_sig:
            side = OrderSide.BUY
        if side is not None:
            # Close reduce-only first; the new side opens only once actually flat.
            self._deferred_entry = (side, close, risk) if risk > 0.0 else None
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_brackets()
            return

        if long_sig and not in_position and risk > 0.0:
            self._enter(OrderSide.BUY, close, risk)
        elif short_sig and not in_position and risk > 0.0:
            self._enter(OrderSide.SELL, close, risk)

    def _advance(self, bar: Bar, *, trade: bool):
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        if self._prev_close is not None and close != 0.0:
            candle_change = (close - self._prev_close) / close * 100.0
            self._candle_changes.append(candle_change)
        self._prev_close = close
        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)

        ma_len = int(self.config.ma_length)
        sma_len = int(self.config.sma_filter_length)
        lookback = int(self.config.range_lookback)
        if len(self._candle_changes) < ma_len or len(self._closes) < sma_len + 1:
            return None

        ma_out = _pine_sma(self._candle_changes, ma_len)
        stdev = _pine_stdev(self._candle_changes, ma_len)
        if ma_out is None or stdev is None:
            return None

        inner = float(self.config.inner_band_mult) * stdev
        outer = float(self.config.outer_band_mult) * stdev
        upper1 = ma_out + inner
        lower1 = ma_out - inner
        upper2 = ma_out + outer
        lower2 = ma_out - outer
        candle_change = self._candle_changes[-1]

        shifted_closes = deque(list(self._closes)[:-1], maxlen=len(self._closes))
        sma_filter = _pine_sma(shifted_closes, sma_len)
        prior_close = self._closes[-2] if len(self._closes) >= 2 else None
        lowest7 = min(list(self._closes)[-lookback:])
        highest7 = max(list(self._closes)[-lookback:])

        vol_long = candle_change <= lower1 and candle_change > lower2
        vol_short = candle_change >= upper1 and candle_change < upper2
        sma_long = sma_filter is not None and prior_close is not None and prior_close > sma_filter
        sma_short = sma_filter is not None and prior_close is not None and prior_close < sma_filter
        long_sig = vol_long and sma_long and close > lowest7
        short_sig = vol_short and sma_short and close < highest7

        risk = 0.0
        if len(self._highs) > lookback and len(self._lows) > lookback:
            hi = list(self._highs)[-(lookback + 1)]
            lo = list(self._lows)[-(lookback + 1)]
            risk = (hi - lo) / lookback

        if not trade:
            return None
        return long_sig, short_sig, risk

    def _enter(self, side: OrderSide, price: float, risk: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        profit = risk * float(self.config.profit_risk_mult)
        loss = risk * float(self.config.loss_risk_mult)
        if side == OrderSide.BUY:
            self._stop_price = price - loss
            self._take_profit_price = price + profit
        else:
            self._stop_price = price + loss
            self._take_profit_price = price - profit
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _stop_hit(self, *, high: float, low: float, is_long: bool) -> bool:
        """Fixed range-bracket stop recorded at entry; no record (e.g. restart) exits."""
        if self._stop_price <= 0.0:
            return True
        if is_long:
            return low <= self._stop_price
        return high >= self._stop_price

    def _take_profit_hit(self, *, high: float, low: float, is_long: bool) -> bool:
        if is_long:
            return high >= self._take_profit_price
        return low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price, contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(float(self.instrument.min_quantity)
                              if self.instrument.min_quantity is not None else None),
                min_notional=(float(self.instrument.min_notional)
                              if self.instrument.min_notional is not None else None),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _avg_entry(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        args = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*args)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._candle_changes.clear()
        self._prev_close = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
