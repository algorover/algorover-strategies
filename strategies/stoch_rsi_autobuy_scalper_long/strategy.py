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
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "stoch-rsi-autobuy-scalper-long"


class StochRsiAutobuyScalperLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    smooth_k: PositiveInt = 3
    smooth_d: PositiveInt = 3
    rsi_period: PositiveInt = 14
    stoch_period: PositiveInt = 14
    entry_k_max: PositiveFloat = 17.0
    exit_k_min: PositiveFloat = 90.0
    exit_k_floor: PositiveFloat = 20.0
    stop_loss_pct: PositiveFloat = 1.5
    take_profit_pct: PositiveFloat = 1.0
    short_sma_period: PositiveInt = 12
    short_sma_change_bars: PositiveInt = 3
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class StochRsiAutobuyScalperLong(Strategy):
    """StochRSI auto-buy scalper with EMA-style SMA exits (long only).

    FMZ index 3686 (Stochastic-RSI-with-Auto-Buy-Scalper-Strategy.md). Pine
    long when flat, ``k < 17`` and ``k > d``; exit on ``k > 90`` with ``k < d``
    and ``ta.falling(k, 2)``, stop at entry * 0.985, or ``shortSmaFlip`` with
    ``k > 20`` after 1% profit. Article mentions 5m; backtest header
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    The source ``stop_loss_pct`` close stop (from the signal close, or the actual average
    entry ``avg_px_open`` after a restart) now cancels open orders and latches
    reduce-only closes until flat with nothing pending. A position without a strategy
    record, or an unexpected short, is closed the same way.
    """

    def __init__(self, config: StochRsiAutobuyScalperLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self.rsi = RelativeStrengthIndex(config.rsi_period, ma_type=MovingAverageType.WILDER)
        hist = config.stoch_period + config.smooth_k + config.smooth_d + 5
        self._rsi_hist: deque[float] = deque(maxlen=hist)
        self._k_raw: deque[float] = deque(maxlen=config.smooth_k)
        self._k_values: deque[float] = deque(maxlen=config.smooth_d + 5)
        self._hlc3: deque[float] = deque(maxlen=config.short_sma_period + config.short_sma_change_bars + 5)
        self._entry_price = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        state = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        risk_exit = False
        if in_position and not self._exit_pending:
            fill = self._fill_price()
            if is_short or fill is None:
                # Unexpected short or no strategy position record: exit, never hold.
                risk_exit = True
            else:
                # Source stop: close below entry x (1 - stop_loss_pct%), entry = signal close
                # or, after a restart, the actual average entry.
                entry = self._entry_price or fill
                pct = float(self.config.stop_loss_pct)
                risk_exit = close * 100.0 < entry * (100.0 - pct)
        if self._exit_pending or risk_exit:
            if self._latch_exit(in_position):
                return
            is_long = False
            self._entry_price = 0.0
        if state is None or self._has_pending():
            return
        k, d, hlc3, short_sma_flip = state

        if is_long:
            entry = self._entry_price or self._average_entry() or close
            take_profit = hlc3 > entry * (1.0 + float(self.config.take_profit_pct) / 100.0)
            stoch_exit = (
                k > float(self.config.exit_k_min)
                and k < d
                and self._k_falling(2)
            )
            sma_exit = short_sma_flip and k > float(self.config.exit_k_floor) and take_profit
            if stoch_exit or sma_exit:
                self.close_all_positions(trade_id, reduce_only=True)
                self._entry_price = 0.0
            return

        if k < float(self.config.entry_k_max) and k > d:
            if self._enter(OrderSide.BUY, close):
                self._entry_price = close

    def _advance(
        self, bar: Bar, *, trade: bool
    ) -> tuple[float, float, float, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        hlc3 = (high + low + close) / 3.0
        self._hlc3.append(hlc3)
        self.rsi.update_raw(close)
        if self.rsi.initialized:
            self._rsi_hist.append(self.rsi.value)
            raw = self._raw_stoch()
            if raw is not None:
                self._k_raw.append(raw)
                k = self._smooth_k()
                if k is not None:
                    self._k_values.append(k)
        k = self._k_values[-1] if self._k_values else None
        d = self._smooth_d()
        if k is None or d is None:
            return None
        short_sma_flip = False
        if trade and len(self._hlc3) >= int(self.config.short_sma_period) + int(
            self.config.short_sma_change_bars
        ):
            window = list(self._hlc3)
            period = int(self.config.short_sma_period)
            change_bars = int(self.config.short_sma_change_bars)
            short_sma_now = sum(window[-period:]) / period
            short_sma_prev = sum(window[-period - change_bars : -change_bars]) / period
            short_sma_flip = (short_sma_now - short_sma_prev) > 0.0 and hlc3 < window[-2]
        return k, d, hlc3, short_sma_flip

    def _raw_stoch(self) -> float | None:
        if len(self._rsi_hist) < self.config.stoch_period:
            return None
        window = list(self._rsi_hist)[-self.config.stoch_period :]
        lowest, highest = min(window), max(window)
        if highest == lowest:
            return 50.0
        return 100.0 * (window[-1] - lowest) / (highest - lowest)

    def _smooth_k(self) -> float | None:
        if len(self._k_raw) < self.config.smooth_k:
            return None
        values = list(self._k_raw)[-self.config.smooth_k :]
        return sum(values) / len(values)

    def _smooth_d(self) -> float | None:
        if len(self._k_values) < self.config.smooth_d:
            return None
        values = list(self._k_values)[-self.config.smooth_d :]
        return sum(values) / len(values)

    def _k_falling(self, bars: int) -> bool:
        if len(self._k_values) < bars + 1:
            return False
        seq = list(self._k_values)[-(bars + 1) :]
        return all(seq[i] < seq[i - 1] for i in range(1, len(seq)))

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return None
        return float(positions[0].avg_px_open)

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

    def _fill_price(self) -> float | None:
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._rsi_hist.clear()
        self._k_raw.clear()
        self._k_values.clear()
        self._hlc3.clear()
        self._entry_price = 0.0
        self._exit_pending = False
