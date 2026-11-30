from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex, SimpleMovingAverage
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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "stoch-rsi-ha-sma-trend-flip"


class StochRsiHaSmaTrendFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    smooth_k: PositiveInt = 3
    smooth_d: PositiveInt = 3
    rsi_length: PositiveInt = 14
    stoch_length: PositiveInt = 14
    overbought: PositiveFloat = 80.0
    oversold: PositiveFloat = 20.0
    sma_length: PositiveInt = 100
    sma_length2: PositiveInt = 50
    sma_length3: PositiveInt = 20
    donchian_length: PositiveInt = 10
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class StochRsiHaSmaTrendFlip(Strategy):
    """StochRSI + Heikin-Ashi flip with SMA stack trend long-short flip.

    FMZ index 4664 (Quantitative-Support-and-Resistance-Oscillation-Strategy.md).
    Long on rising-edge StochRSI/HA buy composite in SMA uptrend; short on sell
    composite in downtrend. Donchian(10) channel breach closes open legs.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and exposure gate, percent stop
    from the actual average entry with an exit latch; Donchian closes and reversals are
    reduce-only and a new side opens only once flat with nothing pending.
    """

    def __init__(self, config: StochRsiHaSmaTrendFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._ma1 = SimpleMovingAverage(int(config.sma_length))
        self._ma2 = SimpleMovingAverage(int(config.sma_length2))
        self._ma3 = SimpleMovingAverage(int(config.sma_length3))
        self._rsi_vals: deque[float] = deque(maxlen=int(config.stoch_length))
        self._raw_k: deque[float] = deque(maxlen=int(config.smooth_k))
        self._k_vals: deque[float] = deque(maxlen=int(config.smooth_d))
        self._highs: deque[float] = deque(maxlen=int(config.donchian_length) + 1)
        self._lows: deque[float] = deque(maxlen=int(config.donchian_length) + 1)
        self._prev_k = 0.0
        self._prev_d = 0.0
        self._ha_open = 0.0
        self._ha_close = 0.0
        self._ha_positive_hist: deque[bool] = deque(maxlen=3)
        self._cross_buy_hist: deque[bool] = deque(maxlen=3)
        self._cross_sell_hist: deque[bool] = deque(maxlen=3)
        self._ha_buy_hist: deque[bool] = deque(maxlen=3)
        self._ha_sell_hist: deque[bool] = deque(maxlen=3)
        self._buy_hist: deque[bool] = deque(maxlen=3)
        self._sell_hist: deque[bool] = deque(maxlen=3)
        self._prev_dc_lower = 0.0
        self._prev_dc_upper = 0.0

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
        # A reversal that could not open before the next bar is stale; the new bar decides.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        # The Donchian breach uses the prior-bar channel, before this bar updates it.
        donchian_exit = (is_long and self._prev_dc_lower > low) or (
            is_short and self._prev_dc_upper < high
        )
        signals = self._advance(bar, trade=True)
        if self._risk_exit(bar):
            return
        closing = False
        if donchian_exit:
            self.close_all_positions(trade_id, reduce_only=True)
            closing = True
            is_long = is_short = False

        if signals is None or self._has_pending():
            return
        signal_buy, signal_sell, uptrend = signals
        close = bar.close.as_double()
        if signal_buy and uptrend and not is_long:
            self._reverse_to(OrderSide.BUY, close, closing=closing)
        elif signal_sell and not uptrend and not is_short:
            self._reverse_to(OrderSide.SELL, close, closing=closing)

    def _stoch_rsi_kd(self) -> tuple[float, float] | None:
        if len(self._rsi_vals) < int(self.config.stoch_length):
            return None
        low_r = min(self._rsi_vals)
        high_r = max(self._rsi_vals)
        cur = self._rsi_vals[-1]
        raw = 50.0 if high_r == low_r else 100.0 * (cur - low_r) / (high_r - low_r)
        self._raw_k.append(raw)
        if len(self._raw_k) < int(self.config.smooth_k):
            return None
        k = sum(self._raw_k) / len(self._raw_k)
        self._k_vals.append(k)
        if len(self._k_vals) < int(self.config.smooth_d):
            return None
        d = sum(self._k_vals) / len(self._k_vals)
        return k, d

    def _update_ha(self, o: float, h: float, l: float, c: float) -> bool:
        ha_close = (o + h + l + c) / 4.0
        if self._ha_open == 0.0 and self._ha_close == 0.0:
            ha_open = (o + c) / 2.0
        else:
            ha_open = (self._ha_open + self._ha_close) / 2.0
        self._ha_open = ha_open
        self._ha_close = ha_close
        return ha_close >= ha_open

    @staticmethod
    def _rising_edge(hist: deque[bool]) -> bool:
        if len(hist) < 3:
            return False
        items = list(hist)
        return items[-1] and not items[-2] and not items[-3]

    @staticmethod
    def _any_recent(hist: deque[bool]) -> bool:
        return any(hist)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool] | None:
        o = bar.open.as_double()
        h = bar.high.as_double()
        l = bar.low.as_double()
        c = bar.close.as_double()
        self._highs.append(h)
        self._lows.append(l)
        self._rsi.update_raw(c)
        self._ma1.update_raw(c)
        self._ma2.update_raw(c)
        self._ma3.update_raw(c)
        if not (
            self._rsi.initialized
            and self._ma1.initialized
            and self._ma2.initialized
            and self._ma3.initialized
        ):
            return None
        self._rsi_vals.append(float(self._rsi.value) * 100.0)
        kd = self._stoch_rsi_kd()
        if kd is None or len(self._highs) < int(self.config.donchian_length) + 1:
            return None
        k, d = kd
        cross_buy = self._prev_k <= self._prev_d and k > d and k < float(self.config.oversold)
        cross_sell = self._prev_k >= self._prev_d and k < d and k > float(self.config.overbought)
        self._prev_k, self._prev_d = k, d

        positive = self._update_ha(o, h, l, c)
        prev_pos = self._ha_positive_hist[-1] if self._ha_positive_hist else False
        prev2_pos = self._ha_positive_hist[-2] if len(self._ha_positive_hist) >= 2 else False
        ha_buy = positive and not prev_pos and not prev2_pos
        ha_sell = not positive and prev_pos and prev2_pos
        self._ha_positive_hist.append(positive)

        self._cross_buy_hist.append(cross_buy)
        self._cross_sell_hist.append(cross_sell)
        self._ha_buy_hist.append(ha_buy)
        self._ha_sell_hist.append(ha_sell)
        buy = self._any_recent(self._cross_buy_hist) and self._any_recent(self._ha_buy_hist)
        sell = self._any_recent(self._cross_sell_hist) and self._any_recent(self._ha_sell_hist)
        self._buy_hist.append(buy)
        self._sell_hist.append(sell)

        ma1 = float(self._ma1.value)
        ma2 = float(self._ma2.value)
        ma3 = float(self._ma3.value)
        uptrend = ma1 < ma2 < ma3 and c > ma1
        downtrend = ma1 > ma2 > ma3 and c < ma1

        dc_window_low = list(self._lows)[-int(self.config.donchian_length) - 1 : -1]
        dc_window_high = list(self._highs)[-int(self.config.donchian_length) - 1 : -1]
        self._prev_dc_lower = min(dc_window_low)
        self._prev_dc_upper = max(dc_window_high)

        signal_buy = self._rising_edge(self._buy_hist) and uptrend
        signal_sell = self._rising_edge(self._sell_hist) and downtrend
        return signal_buy, signal_sell, uptrend

    def _is_in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )

    def _risk_exit(self, bar: Bar) -> bool:
        """Run the percent stop and exit latch; True while the exit is still in progress."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(bar.high.as_double(), bar.low.as_double(), is_long=is_long)
        if self._exit_pending or stop_hit:
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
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

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, checked on a completed bar."""
        entry = self._average_entry()
        if entry is None or entry <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _reverse_to(self, side: OrderSide, price: float, *, closing: bool = False) -> None:
        """Open from flat, or close the opposite position first and open once flat."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if not closing and (
            (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short)
        ):
            return
        if is_long or is_short:
            # Close reduce-only first; the new side opens only once flat with nothing pending.
            self._deferred_entry = (side, price)
            if not closing:
                self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        self._try_deferred_entry()

    def on_order_canceled(self, event) -> None:
        self._try_deferred_entry()

    def _try_deferred_entry(self) -> None:
        deferred = self._deferred_entry
        if deferred is None or self._exit_pending:
            return
        if self._is_in_position() or self._has_pending():
            return
        self._deferred_entry = None
        side, price = deferred
        self._enter(side, price)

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._rsi.reset()
        self._ma1.reset()
        self._ma2.reset()
        self._ma3.reset()
        self._rsi_vals.clear()
        self._raw_k.clear()
        self._k_vals.clear()
        self._highs.clear()
        self._lows.clear()
        self._ha_open = 0.0
        self._ha_close = 0.0
        self._ha_positive_hist.clear()
        self._cross_buy_hist.clear()
        self._cross_sell_hist.clear()
        self._ha_buy_hist.clear()
        self._ha_sell_hist.clear()
        self._buy_hist.clear()
        self._sell_hist.clear()
