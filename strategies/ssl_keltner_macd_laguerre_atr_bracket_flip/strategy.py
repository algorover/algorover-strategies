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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            return self.value
        self.value = ((self._length - 1) * self.value + tr) / self._length
        return self.value


class _LaguerreRsi:
    def __init__(self, alpha: float) -> None:
        self._gamma = 1.0 - alpha
        self.l0 = self.l1 = self.l2 = self.l3 = 0.0
        self.value = 50.0
        self._started = False

    def update(self, src: float) -> float:
        gamma = self._gamma
        old0, old1, old2 = self.l0, self.l1, self.l2
        self.l0 = (1.0 - gamma) * src + gamma * old0
        self.l1 = -gamma * self.l0 + old0 + gamma * old1
        self.l2 = -gamma * self.l1 + old1 + gamma * old2
        self.l3 = -gamma * self.l2 + old2 + gamma * self.l3
        cu = (
            (self.l0 - self.l1 if self.l0 > self.l1 else 0.0)
            + (self.l1 - self.l2 if self.l1 > self.l2 else 0.0)
            + (self.l2 - self.l3 if self.l2 > self.l3 else 0.0)
        )
        cd = (
            (self.l1 - self.l0 if self.l0 < self.l1 else 0.0)
            + (self.l2 - self.l1 if self.l1 < self.l2 else 0.0)
            + (self.l3 - self.l2 if self.l2 < self.l3 else 0.0)
        )
        total = cu + cd
        self.value = 0.0 if total == 0.0 else 100.0 * cu / total
        self._started = True
        return self.value

    @property
    def initialized(self) -> bool:
        return self._started


STRATEGY_SLUG = "ssl-keltner-macd-laguerre-atr-bracket-flip"


class SslKeltnerMacdLaguerreAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    baseline_length: PositiveInt = 30
    channel_multiplier: PositiveFloat = 0.2
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    laguerre_alpha: PositiveFloat = 0.2
    laguerre_overbought: PositiveFloat = 80.0
    laguerre_oversold: PositiveFloat = 20.0
    atr_length: PositiveInt = 14
    stop_atr_mult: PositiveFloat = 3.0
    reward_risk_ratio: PositiveFloat = 1.8
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class SslKeltnerMacdLaguerreAtrBracketFlip(Strategy):
    """SSL Hybrid Keltner breakout with 4-color MACD and Laguerre RSI filters.

    FMZ index 4282 (Multiple-Indicator-Fusion-Trading-Strategy.md). Long when
    close above upper Keltner band, MACD signal positive, rising positive MACD,
    and Laguerre RSI below overbought; short mirrored. Signal exits on opposite
    band or MACD signal flip. ATR stop with R:R take-profit at entry. ATR filter
    and risk-based sizing omitted; ``notional_fraction`` replaces Pine sizing.
    Source ``period: 5m`` → ``5-MINUTE-LAST-EXTERNAL``.
    Review 2026-08-19: close_long/short use bear/bull MACD signal (Pine closeLong/Short).

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the preset
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    ATR stop/target levels are still fixed at the signal close; after a restart without
    recorded levels they are rebuilt from the actual average fill and current ATR (or
    the position is closed when ATR is unavailable). A stop/target hit latches cancel +
    reduce-only close until flat with nothing pending and opens nothing on that bar. A
    signal exit or reversal closes reduce-only first; the new side opens only in
    ``on_position_closed`` once flat with nothing pending.
    """

    def __init__(self, config: SslKeltnerMacdLaguerreAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("macd_fast_length must be less than macd_slow_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._baseline = ExponentialMovingAverage(int(config.baseline_length))
        self._range_ema = ExponentialMovingAverage(int(config.baseline_length))
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast_length))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow_length))
        self._macd_signal_hist: deque[float] = deque(maxlen=int(config.macd_signal_length))
        self._prev_macd_line = 0.0
        self._laguerre = _LaguerreRsi(float(config.laguerre_alpha))
        self._atr = _WilderAtr(int(config.atr_length))
        self._prev_close: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float, float] | None = None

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
        state = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._bracket_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position) or stop_hit:
                return
            is_long = is_short = in_position = False
        if state is None or self._has_pending():
            return

        exiting = (is_long and state["close_long"]) or (is_short and state["close_short"])
        remaining_long = is_long and not exiting
        remaining_short = is_short and not exiting
        atr_val = self._atr.value
        entry = None
        if state["long"] and not remaining_long and atr_val is not None:
            risk = float(self.config.stop_atr_mult) * atr_val
            entry = (OrderSide.BUY, close, close - risk, close + float(self.config.reward_risk_ratio) * risk)
        elif state["short"] and not remaining_short and atr_val is not None:
            risk = float(self.config.stop_atr_mult) * atr_val
            entry = (OrderSide.SELL, close, close + risk, close - float(self.config.reward_risk_ratio) * risk)
        if in_position and (exiting or entry is not None):
            # Close reduce-only first; a new side opens only once actually flat.
            self._deferred_entry = entry
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if entry is not None:
            self._open(*entry)

    def _open(self, side: OrderSide, price: float, stop: float, take_profit: float) -> None:
        self._stop_price = stop
        self._take_profit_price = take_profit
        if not self._enter(side, price):
            self._clear_brackets()

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_brackets()
        if self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(*entry)

    def _bracket_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Source ATR stop / R:R target; rebuilt from the actual fill when unrecorded."""
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            entry = self._entry_price()
            atr_val = self._atr.value
            if entry is None or atr_val is None:
                # Unprotected net position (e.g. restart without state): exit.
                return True
            risk = float(self.config.stop_atr_mult) * atr_val
            reward = float(self.config.reward_risk_ratio) * risk
            self._stop_price = entry - risk if is_long else entry + risk
            self._take_profit_price = entry + reward if is_long else entry - reward
        high = bar.high.as_double()
        low = bar.low.as_double()
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._baseline.update_raw(close)
        tr = max(high - low, abs(high - close), abs(low - close))
        self._range_ema.update_raw(tr)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        self._laguerre.update(close)
        self._atr.update(high, low, close)

        if not self._baseline.initialized or not self._range_ema.initialized:
            return None
        if not self._macd_fast.initialized or not self._macd_slow.initialized:
            return None
        curr_macd = float(self._macd_fast.value) - float(self._macd_slow.value)
        prev_macd = self._prev_macd_line
        self._macd_signal_hist.append(curr_macd)
        if len(self._macd_signal_hist) < int(self.config.macd_signal_length):
            self._prev_macd_line = curr_macd
            self._prev_close = close
            return None
        signal_line = sum(self._macd_signal_hist) / len(self._macd_signal_hist)
        self._prev_macd_line = curr_macd

        bbmc = float(self._baseline.value)
        mult = float(self.config.channel_multiplier)
        upperk = bbmc + float(self._range_ema.value) * mult
        lowerk = bbmc - float(self._range_ema.value) * mult
        larsi = self._laguerre.value

        bull_ssl = close > upperk
        bear_ssl = close < lowerk
        bull_signal = signal_line > 0.0
        bear_signal = signal_line < 0.0
        bull_macd = curr_macd > prev_macd and prev_macd > 0.0
        bear_macd = curr_macd < prev_macd and prev_macd < 0.0
        bull_larsi = larsi < float(self.config.laguerre_overbought)
        bear_larsi = larsi > float(self.config.laguerre_oversold)

        self._prev_close = close
        return {
            "long": bull_ssl and bull_signal and bull_macd and bull_larsi,
            "short": bear_ssl and bear_signal and bear_macd and bear_larsi,
            "close_long": bear_ssl or bear_signal,
            "close_short": bull_ssl or bull_signal,
        }

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._baseline.reset()
        self._range_ema.reset()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal_hist.clear()
        self._prev_macd_line = 0.0
        self._laguerre = _LaguerreRsi(float(self.config.laguerre_alpha))
        self._prev_close = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
