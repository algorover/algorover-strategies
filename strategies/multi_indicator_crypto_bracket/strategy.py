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
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "multi-indicator-crypto-bracket"


class MultiIndicatorCryptoBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    take_profit_pct: PositiveFloat = 1.2
    stop_loss_pct: PositiveFloat = 1.38
    roc_length: PositiveInt = 185
    smoothing_length: PositiveInt = 49
    channel_length: PositiveInt = 43
    channel_offset: PositiveInt = 90
    bears_ema_period: PositiveInt = 61
    bop_rma_period: PositiveInt = 15
    sma_period: PositiveInt = 74
    sma_shift: PositiveInt = 37
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MultiIndicatorCryptoBracket(Strategy):
    """Multi-indicator crypto consensus entries with point brackets.

    FMZ index 3268 (Multi-Indicator-Quantitative-Strategy-for-Cryptocurrencies.md).
    Long when shifted SMA pierces the bar, smoothed ROC is negative, open is below
    offset Donchian lower, Bears Power turns up, and smoothed BoP rises; short is
    symmetric. Source ``period: 4m`` is unsupported on Binance → ``1-HOUR-LAST-EXTERNAL``.
    Managed ``order_fraction`` sizing replaces Pine sizing.

    2026-08-14: Pine's ``TP = input(3000)`` / ``SL = input(3443)`` are literal
    dollar offsets (``/100``) calibrated for BTC_USDT at ~$26k during the
    source's unsupported 4m/1-week backtest window (~0.12%/0.13% of price).
    Kept as literal price offsets they broke on any other instrument/price
    scale (e.g. an HYPE entry near $50 made the $30/$34 offsets 60-70% of
    price — brackets effectively never hit) and, remapped as-is onto 1h bars,
    a 0.12% bracket would trip on almost every bar's normal range. Ported as
    ``take_profit_pct`` / ``stop_loss_pct`` (percentage of entry price)
    preserving the original TP:SL ratio (3000:3443) at a magnitude sized for
    1h bars instead of the source's 4m scalp magnitude; sweep may recalibrate.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). The percent bracket stop is
    the loss exit: a completed-bar breach cancels open orders and closes reduce-only,
    latching until flat with nothing pending. A reversal closes reduce-only first and
    opens only in ``on_position_closed`` once flat with no pending orders. After a
    restart the bracket is rebuilt from the actual average fill (``avg_px_open``); a net
    position without a strategy position record is closed through the latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    restart bracket rebuild and exit latch.
    """

    def __init__(self, config: MultiIndicatorCryptoBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        cap = max(
            int(config.roc_length) + int(config.smoothing_length),
            int(config.channel_length) + int(config.channel_offset),
            int(config.sma_period) + int(config.sma_shift),
        ) + 8
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_bar_type = config.bar_type
        self._smooth = ExponentialMovingAverage(int(config.smoothing_length))
        self._ma_hist: deque[float] = deque(maxlen=cap)
        self._sma = SimpleMovingAverage(int(config.sma_period))
        self._sma_hist: deque[float] = deque(maxlen=cap)
        self._highs: deque[float] = deque(maxlen=cap)
        self._lows: deque[float] = deque(maxlen=cap)
        self._upper_hist: deque[float] = deque(maxlen=cap)
        self._lower_hist: deque[float] = deque(maxlen=cap)
        self._bears_ema = ExponentialMovingAverage(int(config.bears_ema_period))
        self._bp_hist: deque[float] = deque(maxlen=4)
        self._bop_rma: float | None = None
        self._bop_seed: deque[float] = deque(maxlen=int(config.bop_rma_period))
        self._sbop_hist: deque[float] = deque(maxlen=4)
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
            self._advance(data, manage=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_missing = False
        if in_position and self._stop_price <= 0.0:
            # Restart without bracket state: rebuild it from the actual average fill.
            entry = self._strategy_entry()
            if entry is None:
                stop_missing = True
            else:
                self._set_brackets(entry=entry, long=is_long)
        stop_hit = in_position and self._stop_price > 0.0 and (
            low <= self._stop_price if is_long else high >= self._stop_price
        )
        take_hit = in_position and self._take_profit_price > 0.0 and (
            high >= self._take_profit_price if is_long else low <= self._take_profit_price
        )
        signals = self._advance(bar, manage=True)
        if self._exit_pending or stop_hit or stop_missing:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        elif take_hit:
            # The source submits no entry on a bracket-exit bar (the close is pending).
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_brackets()
            return
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        side = None
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        close = bar.close.as_double()
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._clear_brackets()
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._open(side, close)

    def _advance(self, bar: Bar, *, manage: bool) -> tuple[bool, bool] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        self._smooth.update_raw(close)
        if not self._smooth.initialized:
            return None
        ma_val = float(self._smooth.value)
        self._ma_hist.append(ma_val)
        roc_len = int(self.config.roc_length)
        if len(self._ma_hist) <= roc_len:
            return None
        ma_ago = self._ma_hist[-1 - roc_len]
        mom = ma_val - ma_ago
        if ma_ago == 0:
            sroc = 100.0 if mom != 0 else 0.0
        elif mom == 0:
            sroc = 0.0
        else:
            sroc = 100.0 * mom / ma_ago

        ch_len = int(self.config.channel_length)
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < ch_len:
            return None
        upper = max(list(self._highs)[-ch_len:])
        lower = min(list(self._lows)[-ch_len:])
        self._upper_hist.append(upper)
        self._lower_hist.append(lower)
        offset = int(self.config.channel_offset)
        if len(self._upper_hist) <= offset:
            return None
        dc_up = self._upper_hist[-1 - offset]
        dc_low = self._lower_hist[-1 - offset]

        self._bears_ema.update_raw(close)
        if not self._bears_ema.initialized:
            return None
        bp = low - float(self._bears_ema.value)
        self._bp_hist.append(bp)

        range_ = high - low
        bop = 0.0 if range_ == 0 else (close - open_) / range_
        sbop = self._update_bop_rma(bop)
        if sbop is None:
            return None
        self._sbop_hist.append(sbop)

        self._sma.update_raw(close)
        if not self._sma.initialized:
            return None
        self._sma_hist.append(float(self._sma.value))
        shift = int(self.config.sma_shift)
        if len(self._sma_hist) <= shift:
            return None
        sma_sh = self._sma_hist[-1 - shift]

        if not manage:
            return (False, False)
        if len(self._bp_hist) < 3 or len(self._sbop_hist) < 2:
            return (False, False)

        ma_pierce = sma_sh > low and sma_sh < high
        long_sig = (
            ma_pierce
            and sroc < 0
            and open_ < dc_low
            and self._bp_hist[-2] < self._bp_hist[-1]
            and self._bp_hist[-2] < self._bp_hist[-3]
            and self._sbop_hist[-2] < self._sbop_hist[-1]
        )
        short_sig = (
            ma_pierce
            and sroc > 0
            and open_ > dc_up
            and self._bp_hist[-2] > self._bp_hist[-1]
            and self._bp_hist[-2] > self._bp_hist[-3]
            and self._sbop_hist[-2] > self._sbop_hist[-1]
        )
        return long_sig, short_sig

    def _update_bop_rma(self, value: float) -> float | None:
        period = int(self.config.bop_rma_period)
        self._bop_seed.append(value)
        if self._bop_rma is None:
            if len(self._bop_seed) < period:
                return None
            self._bop_rma = sum(self._bop_seed) / period
            return self._bop_rma
        self._bop_rma = (self._bop_rma * (period - 1) + value) / period
        return self._bop_rma

    def _set_brackets(self, *, entry: float, long: bool) -> None:
        tp = entry * float(self.config.take_profit_pct) / 100.0
        sl = entry * float(self.config.stop_loss_pct) / 100.0
        if long:
            self._take_profit_price = entry + tp
            self._stop_price = entry - sl
        else:
            self._take_profit_price = entry - tp
            self._stop_price = entry + sl

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._clear_brackets()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _strategy_entry(self) -> float | None:
        """Actual average fill of the strategy position record, or None when missing."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _open(self, side: OrderSide, close: float) -> None:
        """Submit one sized opening, then anchor the bracket at the signal close."""
        if self._enter(side, close):
            self._set_brackets(entry=close, long=side == OrderSide.BUY)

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
        self._smooth.reset()
        self._sma.reset()
        self._bears_ema.reset()
        self._ma_hist.clear()
        self._sma_hist.clear()
        self._highs.clear()
        self._lows.clear()
        self._upper_hist.clear()
        self._lower_hist.clear()
        self._bp_hist.clear()
        self._sbop_hist.clear()
        self._bop_rma = None
        self._bop_seed.clear()
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
