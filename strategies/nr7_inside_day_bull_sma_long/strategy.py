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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "nr7-inside-day-bull-sma-long"


def _simple_moving_average(values: deque[float]) -> float:
    return sum(values) / float(len(values))


class Nr7InsideDayBullSmaLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_length: PositiveInt = 2
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 30


class Nr7InsideDayBullSmaLong(Strategy):
    """NR7 inside-day bullish SMA-slope long with bullish-bar exit.

    FMZ index 5131 (窄幅震荡内收突破策略Narrow-Range-Inside-Day-Breakout-Strategy.md).
    Long when NR7 + inside day + bullish bar + SMA slope up; close on any bullish
    bar (``open < close``). Changelog 2026-08-20: exit follows Pine close, not
    bearish (REAL_BUG). Source ``period: 10m`` is unsupported on Binance;
    ``1-HOUR-LAST-EXTERNAL`` with SMA length rescaled 14 → 2.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). The source has no loss
    exit, so ``stop_loss_pct`` from the actual average fill (``avg_px_open``) is checked
    on every completed signal bar; it cancels open orders and closes reduce-only,
    latching until actually flat with nothing pending. A net position without a
    strategy position record, or an unexpected short, is closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, avg_px_open stop and
    exit latch.
    """

    def __init__(self, config: Nr7InsideDayBullSmaLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.01 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.01 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry = None
        self.signal_bar_type = config.bar_type
        self._highs: deque[float] = deque(maxlen=8)
        self._lows: deque[float] = deque(maxlen=8)
        self._ranges: deque[float] = deque(maxlen=7)
        self._closes: deque[float] = deque(maxlen=int(config.sma_length) + 1)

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
        signals = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        # Long-only: an unexpected short is closed rather than held.
        risk_exit = is_short or (is_long and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        ))
        if self._exit_pending or risk_exit:
            if self._latch_exit(in_position):
                return
            is_long = False
        if signals is None:
            return
        trade_id = self.config.instrument_id
        if signals["enter_long"] and not is_long and not self._has_pending():
            self._enter(OrderSide.BUY, bar.close.as_double())
            is_long = True
        if is_long and signals["exit_long"] and not self._has_pending():
            self.close_all_positions(trade_id, reduce_only=True)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._ranges.append(high - low)
        self._closes.append(close)
        if len(self._ranges) < 7 or len(self._highs) < 2 or len(self._closes) < int(self.config.sma_length) + 1:
            return None

        nr7 = all(
            self._ranges[-1] < self._ranges[-offset]
            for offset in range(2, 8)
        )
        inside_day = high < self._highs[-2] and low > self._lows[-2]
        nr7id = nr7 and inside_day
        bullish = open_ < close
        closes = list(self._closes)
        prev_ma = _simple_moving_average(deque(closes[:-1], maxlen=len(closes) - 1))
        ma = _simple_moving_average(self._closes)
        ma_up = ma > prev_ma
        enter_long = nr7id and bullish and ma_up
        exit_long = bullish
        if not trade:
            return None
        return {"enter_long": enter_long, "exit_long": exit_long}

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """stop_loss_pct from the actual average fill; missing record means exit."""
        entry = self._strategy_entry()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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
        self._highs.clear()
        self._lows.clear()
        self._ranges.clear()
        self._closes.clear()
        self._exit_pending = False
        self._deferred_entry = None
