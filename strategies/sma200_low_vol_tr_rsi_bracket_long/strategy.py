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
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma200-low-vol-tr-rsi-bracket-long"


def _true_range(high: float, low: float, prev_close: float | None) -> float:
    if prev_close is None:
        return high - low
    return max(high - low, abs(high - prev_close), abs(low - prev_close))


class Sma200LowVolTrRsiBracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_period: PositiveInt = 200
    rsi_period: PositiveInt = 14
    vol_ma_period: PositiveInt = 20
    tr_ma_period: PositiveInt = 20
    tp_multiplier: PositiveFloat = 1.5
    sl_percent: PositiveFloat = 5.0
    wait_bars: PositiveInt = 3
    rsi_exit: PositiveFloat = 70.0
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Sma200LowVolTrRsiBracketLong(Strategy):
    """SMA200 low-volume/TR long with delayed bracket and RSI exception exit.

    FMZ index 5429 (趋势过滤与异常退出的平滑移动平均止损止盈策略-Smooth-Moving-Average-Stop-Loss-Take-Profit-Strategy-with-Trend-Filter-and-Exception-Exit.md).
    Executable Pine: long when ``close < sma200`` with volume and TR below their
    moving averages; stop at ``close * (1 - sl_percent/100)`` and take-profit at
    ``close * (1 + tp_multiplier)`` after ``wait_bars``; RSI above 70 exits at TP;
    ``downtrend and crossover(close, sma)`` force-closes. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``. Nautilus RSI scaled to 0–100 for Pine thresholds.

    Review 2026-08-21: RSI>70 arms a limit-only take-profit path (no stop) until
    ``wait_bars`` activates the full bracket when RSI is not overbought.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    The source stop (``sl_percent``) and take-profit (``tp_multiplier``) are measured from
    the actual average fill (``avg_px_open``) instead of the signal close. They keep the
    source gating (take-profit only while RSI is above ``rsi_exit``; full bracket after
    ``wait_bars``); after a restart without the local entry bar index the full bracket is
    armed at once from ``avg_px_open``. A bracket hit latches (cancel orders, keep closing
    reduce-only) until flat with nothing pending; a position without a strategy record,
    or an unexpected short, is closed through the same latch.
    """

    def __init__(self, config: Sma200LowVolTrRsiBracketLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.sl_percent < 100.0:
            raise ValueError("sl_percent must be at least 0.1 and below 100")
        if config.tp_multiplier < 0.001:
            raise ValueError("tp_multiplier must be at least 0.001")
        if not 0.0 < config.rsi_exit <= 100.0:
            raise ValueError("rsi_exit must be in (0, 100]")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sma = SimpleMovingAverage(int(config.sma_period))
        self._rsi = RelativeStrengthIndex(int(config.rsi_period))
        self._volumes: deque[float] = deque(maxlen=int(config.vol_ma_period))
        self._trs: deque[float] = deque(maxlen=int(config.tr_ma_period))
        self._prev_close: float | None = None
        self._prev_sma: float | None = None
        self._entry_bar_index: int | None = None
        self._bar_index = 0
        self._exit_mode: str | None = None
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
        signals = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        orphan = in_position and (is_short or self._entry_price() is None)
        if self._exit_pending or orphan:
            self._clear_entry_state()
            if self._latch_exit(in_position):
                return
            is_long = False
        if signals is None or self._has_pending():
            return

        high = bar.high.as_double()
        low = bar.low.as_double()

        if is_long:
            if signals["exception_exit"]:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_entry_state()
                return
            entry = self._entry_price()
            rsi = signals["rsi"]
            if self._entry_bar_index is None:
                # Restart without the local entry bar: arm the full bracket from avg_px_open.
                bars_since = int(self.config.wait_bars)
            else:
                bars_since = self._bar_index - self._entry_bar_index
            if rsi > float(self.config.rsi_exit):
                self._exit_mode = "rsi_limit"
            elif bars_since >= int(self.config.wait_bars):
                self._exit_mode = "full"

            take_profit_hit = high >= entry * (1.0 + float(self.config.tp_multiplier))
            stop_hit = low * 100.0 <= entry * (100.0 - float(self.config.sl_percent))
            if (self._exit_mode == "rsi_limit" and take_profit_hit) or (
                self._exit_mode == "full" and (stop_hit or take_profit_hit)
            ):
                self._clear_entry_state()
                self._latch_exit(True)
            return

        if not is_long and signals["entry"]:
            close = bar.close.as_double()
            self._enter(OrderSide.BUY, close)
            self._entry_bar_index = self._bar_index

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        tr = _true_range(high, low, self._prev_close)

        self._sma.update_raw(close)
        self._rsi.update_raw(close)
        self._volumes.append(volume)
        self._trs.append(tr)

        sma_ready = self._sma.initialized
        rsi_ready = self._rsi.initialized
        vol_ready = len(self._volumes) >= int(self.config.vol_ma_period)
        tr_ready = len(self._trs) >= int(self.config.tr_ma_period)

        entry = exception_exit = False
        rsi_scaled = 0.0
        if trade and sma_ready and rsi_ready and vol_ready and tr_ready:
            sma_val = float(self._sma.value)
            rsi_scaled = float(self._rsi.value) * 100.0
            vol_ma = sum(self._volumes) / len(self._volumes)
            tr_ma = sum(self._trs) / len(self._trs)
            low_volume = volume < vol_ma
            low_tr = tr < tr_ma
            entry = close < sma_val and low_volume and low_tr
            if self._prev_close is not None and self._prev_sma is not None:
                exception_exit = self._prev_close <= self._prev_sma and close > sma_val

        if sma_ready:
            self._prev_sma = float(self._sma.value)
        self._prev_close = close
        self._bar_index += 1

        if not (sma_ready and rsi_ready and vol_ready and tr_ready):
            return None
        if not trade:
            return None
        return {"entry": entry, "exception_exit": exception_exit, "rsi": rsi_scaled}

    def _clear_entry_state(self) -> None:
        self._entry_bar_index = None
        self._exit_mode = None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._sma.reset()
        self._rsi.reset()
        self._volumes.clear()
        self._trs.clear()
        self._prev_close = None
        self._prev_sma = None
        self._clear_entry_state()
        self._bar_index = 0
        self._exit_pending = False
