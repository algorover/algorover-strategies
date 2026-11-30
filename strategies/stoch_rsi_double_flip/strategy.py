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
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "stoch-rsi-double-flip"


def stochastic_value(
    close: float,
    highs: tuple[float, ...],
    lows: tuple[float, ...],
) -> float | None:
    if not highs or len(highs) != len(lows):
        return None
    highest = max(highs)
    lowest = min(lows)
    if highest == lowest:
        return None
    return 100.0 * (close - lowest) / (highest - lowest)


def stoch_rsi_value(rsi_window: tuple[float, ...]) -> float | None:
    if not rsi_window:
        return None
    lo, hi = min(rsi_window), max(rsi_window)
    if hi <= lo:
        return 50.0
    return 100.0 * (rsi_window[-1] - lo) / (hi - lo)


class StochRsiDoubleFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 14
    stoch_period: PositiveInt = 14
    stoch_k_smoothing: PositiveInt = 3
    stoch_d_period: PositiveInt = 3
    stoch_overbought: PositiveFloat = 80.0
    stoch_oversold: PositiveFloat = 20.0
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    warmup_days: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class StochRsiDoubleFlip(Strategy):
    """Stochastic + RSI double-confirmation crossover flip.

    FMZ index 3832 (多因子策略组合Multi-Factor-Strategy-Combination.md). Executable
    Pine only wires the ChartArt double-strategy block; Vix Fix and DMI are plot-only.
    Long on ``crossover(ks,d)`` (price stoch vs StochRSI %D) with StochRSI %K oversold and
    RSI cross up; short symmetric. Pine ``ds`` is ``sma(k, smoothD)`` on StochRSI, not price stoch.
    Source ``period: 1m`` → ``1-MINUTE-LAST-EXTERNAL``.
    Review 2026-08-17: crossover partner is StochRSI ``d`` (``sma(k, smoothD)``), not price-stoch ``ds``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar low (long) / high (short) breaches the percentage from the actual
    average entry (``avg_px_open``), then latches (cancel open orders, keep closing)
    until flat with nothing pending; a position without a strategy record is closed the
    same way. A flip closes first and opens the new side only after
    ``on_position_closed`` proves the account flat with nothing pending.
    Known port issue kept unchanged (owner decision): the RSI cross compares the 0-1
    Nautilus RSI value with the 0-100 ``rsi_oversold``/``rsi_overbought`` levels, so the
    default preset cannot produce entry signals.
    """

    def __init__(self, config: StochRsiDoubleFlipConfig) -> None:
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
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.rsi = RelativeStrengthIndex(config.rsi_period, ma_type=MovingAverageType.WILDER)
        history = max(int(config.stoch_period), int(config.rsi_period)) + 5
        self._highs: deque[float] = deque(maxlen=history)
        self._lows: deque[float] = deque(maxlen=history)
        self._closes: deque[float] = deque(maxlen=history)
        self._rsi_hist: deque[float] = deque(maxlen=int(config.stoch_period))
        self._stoch_rsi_raw: deque[float] = deque(maxlen=int(config.stoch_k_smoothing))
        self._stoch_rsi_k_hist: deque[float] = deque(maxlen=int(config.stoch_d_period))
        self._price_stoch_raw: deque[float] = deque(maxlen=int(config.stoch_k_smoothing))
        self._prev_ks: float | None = None
        self._prev_stoch_rsi_d: float | None = None
        self._prev_rsi: float | None = None
        self._prev_stoch_rsi_k: float | None = None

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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signals = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._loss_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        close = bar.close.as_double()
        if long_sig and not is_long:
            self._stage(OrderSide.BUY, close)
        elif short_sig and not is_short:
            self._stage(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)

        self.rsi.update_raw(close)
        if not self.rsi.initialized:
            return None
        rsi_val = self.rsi.value
        self._rsi_hist.append(rsi_val)
        stoch_rsi_raw = stoch_rsi_value(tuple(self._rsi_hist))
        stoch_rsi_k: float | None = None
        stoch_rsi_d: float | None = None
        if stoch_rsi_raw is not None:
            self._stoch_rsi_raw.append(stoch_rsi_raw)
        smooth_k = int(self.config.stoch_k_smoothing)
        if len(self._stoch_rsi_raw) >= smooth_k:
            stoch_rsi_k = sum(list(self._stoch_rsi_raw)[-smooth_k:]) / smooth_k
            self._stoch_rsi_k_hist.append(stoch_rsi_k)
        smooth_d = int(self.config.stoch_d_period)
        if len(self._stoch_rsi_k_hist) >= smooth_d:
            stoch_rsi_d = sum(list(self._stoch_rsi_k_hist)[-smooth_d:]) / smooth_d

        stoch_period = int(self.config.stoch_period)
        if len(self._highs) < stoch_period:
            return None
        highs_window = tuple(list(self._highs)[-stoch_period:])
        lows_window = tuple(list(self._lows)[-stoch_period:])
        price_stoch_raw = stochastic_value(close, highs_window, lows_window)
        if price_stoch_raw is None:
            return None
        self._price_stoch_raw.append(price_stoch_raw)
        if len(self._price_stoch_raw) < smooth_k:
            return None
        ks = sum(list(self._price_stoch_raw)[-smooth_k:]) / smooth_k
        if stoch_rsi_d is None:
            return None

        long_sig = False
        short_sig = False
        if (
            trade
            and self._prev_ks is not None
            and self._prev_stoch_rsi_d is not None
            and self._prev_rsi is not None
            and stoch_rsi_k is not None
            and self._prev_stoch_rsi_k is not None
        ):
            ks_cross_up = self._prev_ks <= self._prev_stoch_rsi_d and ks > stoch_rsi_d
            ks_cross_down = self._prev_ks >= self._prev_stoch_rsi_d and ks < stoch_rsi_d
            rsi_cross_up = self._prev_rsi <= float(self.config.rsi_oversold) and rsi_val > float(
                self.config.rsi_oversold,
            )
            rsi_cross_down = self._prev_rsi >= float(self.config.rsi_overbought) and rsi_val < float(
                self.config.rsi_overbought,
            )
            if (
                ks_cross_up
                and stoch_rsi_k < float(self.config.stoch_oversold)
                and rsi_cross_up
            ):
                long_sig = True
            if (
                ks_cross_down
                and ks > float(self.config.stoch_overbought)
                and rsi_cross_down
            ):
                short_sig = True

        self._prev_ks = ks
        self._prev_stoch_rsi_d = stoch_rsi_d
        self._prev_rsi = rsi_val
        if stoch_rsi_k is not None:
            self._prev_stoch_rsi_k = stoch_rsi_k

        if not trade:
            return None
        return long_sig, short_sig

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

    def _loss_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._fill_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _stage(self, side: OrderSide, *args) -> None:
        """Open only when flat with nothing pending; otherwise close first and defer."""
        if self._is_flat() and not self._has_pending():
            self._enter(side, *args)
            return
        self._deferred_entry = (side, *args)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._rsi_hist.clear()
        self._stoch_rsi_raw.clear()
        self._stoch_rsi_k_hist.clear()
        self._price_stoch_raw.clear()
        self._prev_ks = None
        self._prev_stoch_rsi_d = None
        self._prev_rsi = None
        self._prev_stoch_rsi_k = None
        self._exit_pending = False
        self._deferred_entry = None
