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
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "mf-rsi-dip-peak-bracket"
MIN_BRACKET_PCT = 0.001
MAX_BRACKET_PCT = 0.99


def _avg_high(values: tuple[float, ...], threshold: float) -> float | None:
    selected = [v for v in values if v > threshold]
    if not selected:
        return None
    return round(sum(selected) / len(selected))


def _avg_low(values: tuple[float, ...], threshold: float) -> float | None:
    selected = [v for v in values if v < threshold]
    if not selected:
        return None
    return round(sum(selected) / len(selected))


def _perc_change(
    opens: tuple[float, ...],
    highs: tuple[float, ...],
    lows: tuple[float, ...],
    closes: tuple[float, ...],
    lkbk: int,
) -> tuple[float, float, float, float, float, float] | None:
    if len(opens) <= lkbk:
        return None
    overall = ((closes[-1] - opens[-(lkbk + 1)]) / opens[-(lkbk + 1)]) * 100.0
    window_highs = highs[-(lkbk + 1) :]
    window_lows = lows[-(lkbk + 1) :]
    highest = max(window_highs)
    lowest = min(window_lows)
    start_open = opens[-(lkbk + 1)]
    prev_open = opens[-2]
    start_to_high = ((highest - start_open) / start_open) * 100.0
    start_to_low = ((lowest - start_open) / start_open) * 100.0
    previous_to_high = ((highest - prev_open) / prev_open) * 100.0
    previous_to_low = ((lowest - prev_open) / prev_open) * 100.0
    previous_bar = ((closes[-2] - opens[-2]) / opens[-2]) * 100.0
    return overall, start_to_high, start_to_low, previous_to_high, previous_to_low, previous_bar


class MfRsiDipPeakBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    overbought: PositiveFloat = 62.0
    oversold: PositiveFloat = 35.0
    lookback_period: PositiveInt = 5
    ob_min: PositiveFloat = 52.0
    ob_lookback_bars: PositiveInt = 25
    os_min: PositiveFloat = 50.0
    os_lookback_bars: PositiveInt = 35
    stoch_smooth_k: PositiveInt = 3
    stoch_smooth_d: PositiveInt = 3
    stop_loss_pct: PositiveFloat = 0.10
    take_profit_pct: PositiveFloat = 0.20
    allow_short: bool = True
    warmup_days: PositiveInt = 45
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MfRsiDipPeakBracket(Strategy):
    """Default RSI dip/peak mode with dynamic RSI bands and percent brackets.

    FMZ index 3835 (Multi-factor-Adaptive-Momentum-Tracking-Strategy.md). Pine
    default (all sub-strategy toggles false) uses ``RSI_OS`` / ``RSI_OB`` entries
    gated by ``rsi_ema > RSI`` / ``k < d`` filters plus ``strategy.exit`` brackets.
    Source ``period: 3m`` → ``3-MINUTE-LAST-EXTERNAL``.
    Review 2026-08-17: ``rsi_ema`` in Pine is ``rsi(haClose, length)`` vs ``rsi(close)`` for ``RSI``.

    Managed runtime contract: entries open only when flat with no pending orders
    and are sized by the shared capital-fraction decision against the Runtime
    exposure snapshot. Brackets are re-derived from the actual average entry price
    every bar (so they survive a restart); a net position without a recoverable
    entry is closed. Bracket and signal exits latch: cancel open orders and keep
    closing reduce-only until actually flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and exit latch.
    """

    def __init__(self, config: MfRsiDipPeakBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        for name in ("stop_loss_pct", "take_profit_pct"):
            value = float(getattr(config, name))
            if not MIN_BRACKET_PCT <= value <= MAX_BRACKET_PCT:
                raise ValueError(f"{name} must be within [{MIN_BRACKET_PCT}, {MAX_BRACKET_PCT}]")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._rsi_ha = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        lb = max(int(config.lookback_period), int(config.ob_lookback_bars), int(config.os_lookback_bars)) + 2
        self._opens: deque[float] = deque(maxlen=lb)
        self._highs: deque[float] = deque(maxlen=lb)
        self._lows: deque[float] = deque(maxlen=lb)
        self._closes: deque[float] = deque(maxlen=lb)
        self._rsi_hist: deque[float] = deque(maxlen=int(config.ob_lookback_bars) + 1)
        self._raw_stoch: deque[float] = deque(maxlen=int(config.stoch_smooth_k))
        self._k_series: deque[float] = deque(maxlen=int(config.stoch_smooth_d))
        self._k = 50.0
        self._d = 50.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        signals = self._advance(bar, trade=True)

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return

        if in_position:
            exit_now = not self._refresh_brackets()
            if not exit_now and is_long:
                exit_now = low <= self._stop_price or high >= self._take_profit_price
            elif not exit_now and is_short:
                exit_now = high >= self._stop_price or low <= self._take_profit_price
            exit_now = (
                exit_now
                or (signals["close_long"] and is_long)
                or (signals["close_short"] and is_short)
            )
            if exit_now:
                self._reset_brackets()
                self._latch_exit(True)
            # Entries are generated only while flat, so nothing else happens this bar.
            return

        if signals["go_long"]:
            self._enter(OrderSide.BUY, close)
        elif signals["go_short"] and self.config.allow_short:
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool]:
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        ha_close = (open_px + high + low + close) / 4.0

        self._opens.append(open_px)
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        self._rsi.update_raw(close)
        self._rsi_ha.update_raw(ha_close)

        result = {
            "go_long": False,
            "go_short": False,
            "close_long": False,
            "close_short": False,
        }
        if not self._rsi.initialized or not self._rsi_ha.initialized:
            return result

        rsi_val = float(self._rsi.value)
        rsi_ema = float(self._rsi_ha.value)
        self._rsi_hist.append(rsi_val)

        lkbk = int(self.config.lookback_period)
        perc = _perc_change(
            tuple(self._opens),
            tuple(self._highs),
            tuple(self._lows),
            tuple(self._closes),
            lkbk,
        )
        true_dip = true_peak = False
        if perc is not None:
            overall, to_high, to_low, last_high, last_low, last_bar = perc
            true_dip = (
                overall < 0
                and to_high > 0
                and to_low < 0
                and last_high > 0
                and last_low < 0
                and last_bar < 0
            )
            true_peak = (
                overall > 0
                and to_high > 0
                and to_low > 0
                and last_high > 0
                and last_low < 0
                and last_bar > 0
            )

        rsi_high = _avg_high(tuple(self._rsi_hist), float(self.config.ob_min))
        rsi_low = _avg_low(tuple(self._rsi_hist), float(self.config.os_min))
        if rsi_high is not None and rsi_low is not None and rsi_high != rsi_low:
            raw_stoch = 100.0 * (rsi_val - rsi_low) / (rsi_high - rsi_low)
            self._raw_stoch.append(raw_stoch)
            if self._raw_stoch:
                self._k = sum(self._raw_stoch) / len(self._raw_stoch)
                self._k_series.append(self._k)
            if self._k_series:
                self._d = sum(self._k_series) / len(self._k_series)

        rsi_os = rsi_val < float(self.config.oversold) and true_dip
        rsi_ob = rsi_val > float(self.config.overbought) and true_peak
        if self.portfolio is not None:
            flat = not self.portfolio.is_net_long(self.config.instrument_id) and not self.portfolio.is_net_short(
                self.config.instrument_id
            )
            is_long = self.portfolio.is_net_long(self.config.instrument_id)
            is_short = self.portfolio.is_net_short(self.config.instrument_id)
        else:
            flat = True
            is_long = is_short = False
        if flat and rsi_ema > rsi_val and self._k < self._d and rsi_os:
            result["go_long"] = True
        if flat and self.config.allow_short and rsi_ema < rsi_val and self._d < self._k and rsi_ob:
            result["go_short"] = True
        if is_long and rsi_ema > rsi_val and self._d > self._k and rsi_ob:
            result["close_long"] = True
        if is_short and rsi_ema < rsi_val and self._k > self._d and rsi_os:
            result["close_short"] = True

        return result

    def _set_brackets(self, entry: float, *, is_long: bool) -> None:
        sl = float(self.config.stop_loss_pct)
        tp = float(self.config.take_profit_pct)
        if is_long:
            self._stop_price = entry * (1.0 - sl)
            self._take_profit_price = entry * (1.0 + tp)
        else:
            self._stop_price = entry * (1.0 + sl)
            self._take_profit_price = entry * (1.0 - tp)

    def _refresh_brackets(self) -> bool:
        """Re-derive brackets from the actual average entry; False when unrecoverable."""
        entry = self._avg_entry()
        if entry <= 0.0:
            return False
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        self._set_brackets(entry, is_long=is_long)
        return True

    def _reset_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._set_brackets(price, is_long=side == OrderSide.BUY)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._opens.clear()
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._rsi_hist.clear()
        self._raw_stoch.clear()
        self._k_series.clear()
        self._reset_brackets()
        self._exit_pending = False
        self._deferred_entry = None
