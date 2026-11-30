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
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma10-norm-macd-rsi-flip"


class Sma10NormMacdRsiFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_length: PositiveInt = 10
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 21
    macd_trigger: PositiveInt = 10
    macd_normalize: PositiveInt = 50
    rsi_length: PositiveInt = 14
    rsi_ma_length: PositiveInt = 50
    warmup_days: PositiveInt = 90
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Sma10NormMacdRsiFlip(Strategy):
    """SMA10 filter with normalized MACD trigger and RSI MA gate.

    FMZ index 4096 (Multi-Timeframe-Trend-Tracking-Strategy.md / SPX Strategy).
    Long when close>=SMA10, RSI>=RSI_SMA50, Trigger<MacNorm; short when close<SMA10,
    RSI<RSI_SMA50, Trigger>=MacNorm. Close on cross of close/SMA, Trigger/MacNorm, or RSI/RSI_MA.
    No ``request.security`` in Pine; source ``basePeriod: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). A
    reversal closes reduce-only first and opens the new side only in
    ``on_position_closed`` once the account is flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry, then latches until flat
    with nothing pending.
    """

    def __init__(self, config: Sma10NormMacdRsiFlipConfig) -> None:
        super().__init__(config)
        if config.macd_fast >= config.macd_slow:
            raise ValueError("macd_fast must be less than macd_slow")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._sma = SimpleMovingAverage(int(config.sma_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._rsi_ma = SimpleMovingAverage(int(config.rsi_ma_length))
        self._closes: deque[float] = deque(maxlen=max(int(config.macd_normalize) + 5, 120))
        self._mac_norm = 0.0
        self._trigger = 0.0
        self._prev_close = 0.0
        self._prev_sma = 0.0
        self._prev_mac_norm = 0.0
        self._prev_trigger = 0.0
        self._prev_rsi = 0.0
        self._prev_rsi_ma = 0.0
        self._macd_history: deque[float] = deque(maxlen=int(config.macd_normalize))
        self._norm_history: deque[float] = deque(maxlen=int(config.macd_trigger) + 2)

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
        signals = self._signals(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None:
            return
        exiting = (is_long and signals["exit_long"]) or (is_short and signals["exit_short"])
        side = None
        if signals["long"] and (not is_long or exiting):
            side = OrderSide.BUY
        elif signals["short"] and (not is_short or exiting):
            side = OrderSide.SELL
        if exiting or (side is not None and in_position):
            # Close reduce-only first; a new side opens only once actually flat.
            if side is not None and not self._has_pending():
                self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        if side is None or self._has_pending():
            return
        self._enter(side, close)

    def _signals(self, bar: Bar) -> dict[str, bool] | None:
        result = self._advance(bar, trade=True)
        if result is None:
            return None
        buy_sig, short_sig, sell_sig = result
        return {"long": buy_sig, "short": short_sig, "exit_long": sell_sig, "exit_short": sell_sig}

    def _ema(self, value: float, prev: float | None, length: int) -> float:
        if prev is None:
            return value
        alpha = 2.0 / (length + 1.0)
        return alpha * value + (1.0 - alpha) * prev

    def _wma(self, values: list[float]) -> float:
        weights = list(range(1, len(values) + 1))
        return sum(v * w for v, w in zip(values, weights)) / sum(weights)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool] | None:
        c = bar.close.as_double()
        prev_close, prev_sma = self._prev_close, self._prev_sma
        prev_mac, prev_trig = self._prev_mac_norm, self._prev_trigger
        prev_rsi, prev_rsi_ma = self._prev_rsi, self._prev_rsi_ma

        self._sma.update_raw(c)
        self._rsi.update_raw(c)
        if self._rsi.initialized:
            self._rsi_ma.update_raw(float(self._rsi.value))

        self._closes.append(c)
        if len(self._closes) < int(self.config.macd_slow):
            return None

        closes = list(self._closes)
        fast_ema = closes[0]
        slow_ema = closes[0]
        for price in closes:
            fast_ema = self._ema(price, fast_ema, int(self.config.macd_fast))
            slow_ema = self._ema(price, slow_ema, int(self.config.macd_slow))
        ratio = min(fast_ema, slow_ema) / max(fast_ema, slow_ema)
        mac = (2.0 - ratio - 1.0) if fast_ema > slow_ema else ratio - 1.0
        self._macd_history.append(mac)
        if len(self._macd_history) < int(self.config.macd_normalize):
            return None
        mac_window = list(self._macd_history)
        low = min(mac_window)
        high = max(mac_window)
        mac_norm = ((mac - low) / (high - low + 0.000001) * 2.0) - 1.0
        self._mac_norm = mac_norm
        self._norm_history.append(mac_norm)
        if len(self._norm_history) < int(self.config.macd_trigger):
            return None
        self._trigger = self._wma(list(self._norm_history)[-int(self.config.macd_trigger) :])

        if not self._sma.initialized or not self._rsi.initialized or not self._rsi_ma.initialized:
            return None

        sma = float(self._sma.value)
        rsi = float(self._rsi.value)
        rsi_ma = float(self._rsi_ma.value)
        trigger_above = self._trigger >= mac_norm
        trigger_under = self._trigger < mac_norm
        data_o = c >= sma
        data_u = c < sma
        rsi_above = rsi >= rsi_ma
        rsi_under = rsi < rsi_ma
        buy_sig = rsi_above and trigger_under and data_o
        short_sig = rsi_under and trigger_above and data_u

        sell_sig = False
        if trade and prev_sma > 0.0:
            sell_sig = (
                (prev_close <= prev_sma and c > sma)
                or (prev_close >= prev_sma and c < sma)
                or (prev_trig <= prev_mac and self._trigger > mac_norm)
                or (prev_trig >= prev_mac and self._trigger < mac_norm)
                or (prev_rsi <= prev_rsi_ma and rsi > rsi_ma)
                or (prev_rsi >= prev_rsi_ma and rsi < rsi_ma)
            )

        self._prev_close = c
        self._prev_sma = sma
        self._prev_mac_norm = mac_norm
        self._prev_trigger = self._trigger
        self._prev_rsi = rsi
        self._prev_rsi_ma = rsi_ma

        if not trade:
            return None
        return buy_sig, short_sig, sell_sig

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= entry * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= entry * (100.0 + pct)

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

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            )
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._sma.reset()
        self._rsi.reset()
        self._rsi_ma.reset()
        self._closes.clear()
        self._macd_history.clear()
        self._norm_history.clear()
        self._mac_norm = 0.0
        self._trigger = 0.0
        self._prev_close = 0.0
        self._prev_sma = 0.0
        self._prev_mac_norm = 0.0
        self._prev_trigger = 0.0
        self._prev_rsi = 0.0
        self._prev_rsi_ma = 0.0
        self._exit_pending = False
        self._deferred_entry = None
