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

STRATEGY_SLUG = "fibonacci-ema-atr-band-pct-bracket-flip"


class FibonacciEmaAtrBandPctBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 14
    atr_length: PositiveInt = 14
    fib_ratio_2: PositiveFloat = 1.618
    fib_ratio_3: PositiveFloat = 2.618
    fib_ratio_4: PositiveFloat = 4.236
    long_stop_pct: PositiveFloat = 0.04
    long_tp_pct: PositiveFloat = 0.015
    short_stop_pct: PositiveFloat = 0.04
    short_tp_pct: PositiveFloat = 0.015
    allow_long: bool = True
    allow_short: bool = True
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 30


class FibonacciEmaAtrBandPctBracketFlip(Strategy):
    """EMA±ATR×Fibonacci band stance entries with percent brackets.

    FMZ index 5795 (黄金分割波段震荡策略Fibonacci-Band-Oscillation-Strategy.md).
    Executable Pine: compare ``close`` to prior-bar bands; default long when
    ``close > FIBOTOP2[1]`` (Pine ``prefm`` purple option uses TOP2), short when
    ``close < FIBOBOT1[1]``; flat-only entries; 4% stop / 1.5% TP brackets.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    2026-08-21 review: always run ``_advance`` before pending gate; pending only blocks entries.

    Managed runtime contract: one netting position (flat-only entries) sized by
    the shared capital-fraction decision against the Runtime exposure snapshot.
    A stop or take-profit exit cancels orders and latches reduce-only closes until
    actually flat with nothing pending, with no entry on that bar. After a restart
    without an entry price the brackets are rebuilt from the actual average fill;
    a net position without a strategy position record is closed.
    """

    def __init__(self, config: FibonacciEmaAtrBandPctBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        for stop in (config.long_stop_pct, config.short_stop_pct):
            if not 0.001 <= stop < 1.0:
                raise ValueError("stop fractions must be in [0.001, 1)")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._prev_close: float | None = None
        self._tr_window: deque[float] = deque(maxlen=int(config.atr_length))
        self._prev_band_top2: float | None = None
        self._prev_band_bot1: float | None = None
        self._entry_price = 0.0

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

        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        unprotected = in_position and not self._rebuild_entry_if_missing()
        enter_long, enter_short, exit_long, exit_short = self._advance(bar, trade=True)

        if (
            self._exit_pending
            or unprotected
            or (exit_long and is_long)
            or (exit_short and is_short)
        ):
            self._entry_price = 0.0
            self._run_exit_latch(in_position)
            return

        if self._has_pending():
            return

        if not in_position:
            close = bar.close.as_double()
            if enter_long and self.config.allow_long:
                self._entry_price = close
                self._enter(OrderSide.BUY, close)
            elif enter_short and self.config.allow_short:
                self._entry_price = close
                self._enter(OrderSide.SELL, close)

    def _rebuild_entry_if_missing(self) -> bool:
        """Rebuild a missing entry price (e.g. after restart) from the actual average fill.

        Returns False when no stop can be derived, so the caller fails closed.
        """
        if self._entry_price > 0.0:
            return True
        average = max((float(p.avg_px_open) for p in self._open_positions()), default=0.0)
        if average <= 0.0:
            return False
        self._entry_price = average
        return True

    def _atr_sma(self) -> float | None:
        if len(self._tr_window) < int(self.config.atr_length):
            return None
        return sum(self._tr_window) / len(self._tr_window)

    def _bands(self, ema: float, atr: float) -> tuple[float, float, float, float, float, float, float, float]:
        r1 = atr
        r2 = atr * float(self.config.fib_ratio_2)
        r3 = atr * float(self.config.fib_ratio_3)
        r4 = atr * float(self.config.fib_ratio_4)
        return (
            ema + r4,
            ema + r3,
            ema + r2,
            ema + r1,
            ema - r1,
            ema - r2,
            ema - r3,
            ema - r4,
        )

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_close = self._prev_close

        tr = high - low
        if prev_close is not None:
            tr = max(tr, abs(high - prev_close), abs(low - prev_close))
        self._tr_window.append(tr)
        self._ema.update_raw(close)

        enter_long = enter_short = exit_long = exit_short = False
        prev_top2 = self._prev_band_top2
        prev_bot1 = self._prev_band_bot1

        atr = self._atr_sma()
        if self._ema.initialized and atr is not None:
            bands = self._bands(float(self._ema.value), atr)
            _top4, _top3, top2, _top1, bot1, _bot2, _bot3, _bot4 = bands
            if trade and prev_top2 is not None and prev_bot1 is not None:
                enter_long = self.config.allow_long and close > prev_top2
                enter_short = self.config.allow_short and close < prev_bot1
                if self._entry_price > 0.0:
                    if self.portfolio.is_net_long(self.config.instrument_id):
                        # Scaled by 100 so an exact touch of the level is not missed.
                        entry = self._entry_price
                        stop = 100.0 - 100.0 * float(self.config.long_stop_pct)
                        target = 100.0 + 100.0 * float(self.config.long_tp_pct)
                        exit_long = close * 100.0 <= entry * stop or close * 100.0 >= entry * target
                    elif self.portfolio.is_net_short(self.config.instrument_id):
                        entry = self._entry_price
                        stop = 100.0 + 100.0 * float(self.config.short_stop_pct)
                        target = 100.0 - 100.0 * float(self.config.short_tp_pct)
                        exit_short = close * 100.0 >= entry * stop or close * 100.0 <= entry * target
            self._prev_band_top2 = top2
            self._prev_band_bot1 = bot1

        self._prev_close = close
        return enter_long, enter_short, exit_long, exit_short

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _has_pending(self) -> bool:
        instrument_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _run_exit_latch(self, in_position: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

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
        self._ema.reset()
        self._prev_close = None
        self._tr_window.clear()
        self._prev_band_top2 = None
        self._prev_band_bot1 = None
        self._entry_price = 0.0
        self._exit_pending = False
