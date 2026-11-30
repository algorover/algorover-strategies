from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import (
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

STRATEGY_SLUG = "macd-div-rsi-bb-bottom-long"


class MacdDivRsiBbBottomLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    rsi_length: PositiveInt = 14
    rsi_oversold: PositiveFloat = 31.1
    ema_length: PositiveInt = 99
    bb_length: PositiveInt = 20
    divergence_lookback: PositiveInt = 60
    ema_high_lookback: PositiveInt = 15
    range_pct: PositiveFloat = 3.0
    take_profit_pct: PositiveFloat = 10.0
    stop_loss_pct: PositiveFloat = 2.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MacdDivRsiBbBottomLong(Strategy):
    """MACD bullish divergence or range-dump long with percent TP/SL.

    FMZ index 4550 (底部猎人策略Bottom-Hunter-Strategy.md). Executable Pine:
    ``buySignal1`` = current low below prior-60 lowest low while MACD line is
    above prior-60 lowest MACD, last 15 highs below EMA99, RSI < 31.1;
    ``buySignal2`` = high below EMA99, bar range ≥ 3% of low, bearish close,
    high below SMA20 basis. Long on either; TP 10% / SL 2% of ``buyPrice``
    (code literals 1.1 / 0.98, not the comments). Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. Close-touch approximates ``strategy.exit`` limit/stop.
    Managed ``order_fraction`` replaces unspecified Pine qty.

    Managed runtime contract: opening orders go only through the shared
    capital-fraction decision with the Runtime exposure snapshot, only when flat
    with no pending orders. Take-profit and stop exits run on every live bar (not
    gated on indicator readiness), cancel open orders and close reduce-only,
    latching until actually flat with nothing pending. The stop also applies from
    the actual average fill (``avg_px_open``) so a re-anchored ``buyPrice`` cannot
    widen the loss; after a restart ``buyPrice`` is rebuilt from ``avg_px_open``.
    A net short or a net position without a strategy position record is closed
    through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, exit latch,
    avg_px_open stop floor and restart rebuild.
    """

    def __init__(self, config: MacdDivRsiBbBottomLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.fast_length >= config.slow_length:
            raise ValueError("MACD fast length must be less than slow length")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = ExponentialMovingAverage(int(config.fast_length))
        self._slow = ExponentialMovingAverage(int(config.slow_length))
        self._ema99 = ExponentialMovingAverage(int(config.ema_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._basis = SimpleMovingAverage(int(config.bb_length))
        look = max(int(config.divergence_lookback), int(config.ema_high_lookback)) + 2
        self._lows: deque[float] = deque(maxlen=look)
        self._highs: deque[float] = deque(maxlen=look)
        self._macd_hist: deque[float] = deque(maxlen=look)
        self._entry_price: float | None = None
        self._exit_pending = False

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
        buy = self._advance(bar, trade=True)
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        # Long-only: a net short or a position this strategy has no record of is closed.
        orphan = is_short or (is_long and self._avg_entry() is None)
        if self._exit_pending or orphan:
            self._entry_price = None
            if self._latch_exit(in_position):
                return
            is_long = False
        if buy:
            self._entry_price = close
            if not is_long and not self._has_pending():
                self._enter(close)
                is_long = True
        if not is_long:
            return
        avg = self._avg_entry()
        if self._entry_price is None:
            # Restart without buyPrice: rebuild the TP/SL anchor from the actual fill.
            self._entry_price = avg
        if self._entry_price is None:
            return
        take = self._entry_price * (1.0 + float(self.config.take_profit_pct) / 100.0)
        stop = self._entry_price * (1.0 - float(self.config.stop_loss_pct) / 100.0)
        pct = float(self.config.stop_loss_pct)
        avg_stop = avg is not None and close * 100.0 <= avg * (100.0 - pct)
        if close >= take or close <= stop or avg_stop:
            self._entry_price = None
            self._latch_exit(True)

    def _avg_entry(self) -> float | None:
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
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _advance(self, bar: Bar, *, trade: bool) -> bool | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        self._ema99.update_raw(close)
        self._rsi.update_raw(close)
        self._basis.update_raw(close)
        if not (
            self._fast.initialized
            and self._slow.initialized
            and self._ema99.initialized
            and self._rsi.initialized
            and self._basis.initialized
        ):
            return None
        macd_line = float(self._fast.value) - float(self._slow.value)
        self._lows.append(low)
        self._highs.append(high)
        self._macd_hist.append(macd_line)
        look = int(self.config.divergence_lookback)
        if len(self._lows) < look + 1 or len(self._macd_hist) < look + 1:
            return None
        price_low = min(list(self._lows)[-look - 1 : -1])
        macd_low = min(list(self._macd_hist)[-look - 1 : -1])
        divergence = low < price_low and macd_line > macd_low
        ema99 = float(self._ema99.value)
        high_n = int(self.config.ema_high_lookback)
        if len(self._highs) < high_n:
            return None
        all_highs_below = all(h <= ema99 for h in list(self._highs)[-high_n:])
        rsi_below = float(self._rsi.value) < float(self.config.rsi_oversold)
        buy1 = divergence and all_highs_below and rsi_below
        range_pct = ((high - low) / low) * 100.0 if low > 0.0 else 0.0
        buy2 = (
            high < ema99
            and range_pct >= float(self.config.range_pct)
            and close < open_
            and high < float(self._basis.value)
        )
        buy = buy1 or buy2
        if not trade:
            return None
        return buy

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._ema99.reset()
        self._rsi.reset()
        self._basis.reset()
        self._lows.clear()
        self._highs.clear()
        self._macd_hist.clear()
        self._entry_price = None
        self._exit_pending = False
