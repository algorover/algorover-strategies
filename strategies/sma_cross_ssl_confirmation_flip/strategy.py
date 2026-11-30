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
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma-cross-ssl-confirmation-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _ConfirmationBars:
    def __init__(self, period: int) -> None:
        self._period = period
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)
        self._hlv = 0

    def bullish(self, close: float, high: float, low: float) -> bool:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self._period:
            return False
        sma_high = sum(self._highs) / self._period
        sma_low = sum(self._lows) / self._period
        if close > sma_high:
            self._hlv = 1
        elif close < sma_low:
            self._hlv = -1
        ssl_down = sma_high if self._hlv < 0 else sma_low
        ssl_up = sma_low if self._hlv < 0 else sma_high
        return ssl_up > ssl_down


class SmaCrossSslConfirmationFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf_bar_spec: str = "4-HOUR-LAST-EXTERNAL"
    short_length: PositiveInt = 10
    long_length: PositiveInt = 20
    fast_confirmation_period: PositiveInt = 60
    trend_confirmation_period: PositiveInt = 2
    warmup_days: PositiveInt = 90
    stop_loss_pct: PositiveFloat = 8.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SmaCrossSslConfirmationFlip(Strategy):
    """SMA cross with SSL confirmation bars and HTF trend filter.

    FMZ index 4041 (Multi-Timeframe-SMA-Trend-Following-Strategy-with-Dynamic-Stop-Loss.md).
    Pine ``market slayer v3``: SMA 10/20 crossover entries gated by 4h SSL confirmation
    (period 2) and optional fast confirmation bars (period 60). Positions close when HTF
    trend flips. Pine take-profit/stop-loss inputs disabled by default. Source ``period: 6h``
    on ``6-HOUR-LAST-EXTERNAL`` plus ``4-HOUR-LAST-EXTERNAL`` HTF feed.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    Entries still require a flat account with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    signal bar breaches the percentage from the actual average entry, then latches until
    flat with nothing pending.
    """

    def __init__(self, config: SmaCrossSslConfirmationFlipConfig) -> None:
        super().__init__(config)
        if config.short_length >= config.long_length:
            raise ValueError("short_length must be less than long_length")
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
        self.htf_bar_type = BarType.from_str(f"{config.instrument_id}-{config.htf_bar_spec}")
        self._short = SimpleMovingAverage(int(config.short_length))
        self._long = SimpleMovingAverage(int(config.long_length))
        self._fast_confirm = _ConfirmationBars(int(config.fast_confirmation_period))
        self._htf_confirm = _ConfirmationBars(int(config.trend_confirmation_period))
        self._prev_short: float | None = None
        self._prev_long: float | None = None
        self._htf_bullish = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.htf_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.htf_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.htf_bar_type:
            self._update_htf(data)
        if data.bar_type == self.signal_bar_type:
            self._advance_signal(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.htf_bar_type:
            if self.instrument is not None:
                self._update_htf(bar)
            return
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
        if exiting:
            self.close_all_positions(iid, reduce_only=True)
            return
        if in_position or self._has_pending():
            return
        if signals["long"]:
            self._enter(OrderSide.BUY, close)
        elif signals["short"]:
            self._enter(OrderSide.SELL, close)

    def _signals(self, bar: Bar) -> dict[str, bool]:
        # The HTF trend state is read before this bar's signal update, as in the source.
        htf_bullish = self._htf_bullish
        buy_sig, sell_sig = self._advance_signal(bar, trade=True)
        return {"long": buy_sig, "short": sell_sig,
                "exit_long": not htf_bullish, "exit_short": htf_bullish}

    def _update_htf(self, bar: Bar) -> None:
        self._htf_bullish = self._htf_confirm.bullish(
            bar.close.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
        )

    def _advance_signal(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_short = self._prev_short
        prev_long = self._prev_long
        self._short.update_raw(close)
        self._long.update_raw(close)
        self._fast_confirm.bullish(close, high, low)
        buy_sig = sell_sig = False
        if trade and self._short.initialized and self._long.initialized and prev_short is not None and prev_long is not None:
            short_val = float(self._short.value)
            long_val = float(self._long.value)
            buy_sig = (
                _crossed_over(prev_short, prev_long, short_val, long_val)
                and self._htf_bullish
            )
            sell_sig = (
                _crossed_under(prev_short, prev_long, short_val, long_val)
                and not self._htf_bullish
            )
        if self._short.initialized:
            self._prev_short = float(self._short.value)
        if self._long.initialized:
            self._prev_long = float(self._long.value)
        return buy_sig, sell_sig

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
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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
        self.unsubscribe_bars(self.htf_bar_type)

    def on_reset(self) -> None:
        self._prev_short = None
        self._prev_long = None
        self._htf_bullish = False
        self._exit_pending = False
        self._deferred_entry = None
