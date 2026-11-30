from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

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


STRATEGY_SLUG = "rsi-stochrsi-bb-revert-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class RsiStochrsiBbRevertFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_rsi_length: PositiveInt = 6
    fast_rsi_overbought: PositiveFloat = 70.0
    fast_rsi_oversold: PositiveFloat = 20.0
    stoch_rsi_length: PositiveInt = 14
    stoch_length: PositiveInt = 14
    stoch_k_smooth: PositiveInt = 3
    stoch_d_smooth: PositiveInt = 3
    bb_length: PositiveInt = 50
    bb_upper_mult: PositiveFloat = 1.5
    bb_lower_mult: PositiveFloat = 1.5
    warmup_days: PositiveInt = 90
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RsiStochrsiBbRevertFlip(Strategy):
    """RSI, StochRSI and Bollinger revert entries with long/short flip.

    FMZ index 3960 (Multi-indicator-Combined-Quantitative-Trading-Strategy.md).
    Long on StochRSI K/D cross up with fast RSI oversold and price at/below lower BB;
    short on mirrored cross down with fast RSI overbought and price at/above upper BB.
    Unused calendar inputs omitted. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). A
    reversal closes reduce-only first and opens the new side only in
    ``on_position_closed`` once the account is flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry, then latches until flat
    with nothing pending.
    """

    def __init__(self, config: RsiStochrsiBbRevertFlipConfig) -> None:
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
        self._fast_rsi = RelativeStrengthIndex(
            int(config.fast_rsi_length),
            ma_type=MovingAverageType.WILDER,
        )
        self._stoch_rsi = RelativeStrengthIndex(
            int(config.stoch_rsi_length),
            ma_type=MovingAverageType.WILDER,
        )
        self._rsi_hist: deque[float] = deque(maxlen=int(config.stoch_length))
        self._stoch_raw: deque[float] = deque(maxlen=int(config.stoch_k_smooth))
        self._k_hist: deque[float] = deque(maxlen=int(config.stoch_d_smooth))
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._prev_k = 0.0
        self._prev_d = 0.0
        self._prev_fast_rsi = 0.0
        self._prev_close: float | None = None
        self._prev_lower: float | None = None
        self._prev_upper: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None:
            return
        if self._has_pending():
            return
        long_sig, short_sig = signals
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _bb_bands(self) -> tuple[float, float, float] | None:
        if len(self._closes) < self._closes.maxlen:
            return None
        values = list(self._closes)
        basis = sum(values) / len(values)
        deviation = sqrt(sum((v - basis) ** 2 for v in values) / len(values))
        upper = basis + float(self.config.bb_upper_mult) * deviation
        lower = basis - float(self.config.bb_lower_mult) * deviation
        return lower, basis, upper

    def _stoch_kd(self) -> tuple[float, float] | None:
        if not self._stoch_rsi.initialized or len(self._rsi_hist) < self._rsi_hist.maxlen:
            return None
        rsi_vals = list(self._rsi_hist)
        lo, hi = min(rsi_vals), max(rsi_vals)
        raw = 50.0 if hi <= lo else 100.0 * (rsi_vals[-1] - lo) / (hi - lo)
        self._stoch_raw.append(raw)
        if len(self._stoch_raw) < self._stoch_raw.maxlen:
            return None
        k = sum(self._stoch_raw) / len(self._stoch_raw)
        self._k_hist.append(k)
        if len(self._k_hist) < self._k_hist.maxlen:
            return None
        d = sum(self._k_hist) / len(self._k_hist)
        return k, d

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        self._fast_rsi.update_raw(close)
        self._stoch_rsi.update_raw(close)
        self._closes.append(close)
        if self._stoch_rsi.initialized:
            self._rsi_hist.append(float(self._stoch_rsi.value) * 100.0)
        if not self._fast_rsi.initialized:
            return None
        bands = self._bb_bands()
        stoch = self._stoch_kd()
        if bands is None or stoch is None:
            return None
        lower, _, upper = bands
        k, d = stoch
        fast_rsi = float(self._fast_rsi.value) * 100.0
        os_level = float(self.config.fast_rsi_oversold)
        ob_level = float(self.config.fast_rsi_overbought)
        k_cross_up = _crossed_over(self._prev_k, self._prev_d, k, d)
        k_cross_dn = _crossed_under(self._prev_k, self._prev_d, k, d)
        rsi_cross_up = _crossed_over(self._prev_fast_rsi, os_level, fast_rsi, os_level)
        rsi_cross_dn = _crossed_under(self._prev_fast_rsi, ob_level, fast_rsi, ob_level)
        prev_close = self._prev_close
        price_cross_lower = (
            prev_close is not None
            and _crossed_over(prev_close, self._prev_lower or lower, close, lower)
        )
        price_cross_upper = (
            prev_close is not None
            and _crossed_under(prev_close, self._prev_upper or upper, close, upper)
        )
        long_sig = (
            k_cross_up
            and (rsi_cross_up or fast_rsi < os_level)
            and (close < lower or price_cross_lower)
        )
        short_sig = (
            k_cross_dn
            and (fast_rsi > ob_level or rsi_cross_dn)
            and (close > upper or price_cross_upper)
        )
        self._prev_k, self._prev_d = k, d
        self._prev_fast_rsi = fast_rsi
        self._prev_close = close
        self._prev_lower, self._prev_upper = lower, upper
        if not trade:
            return long_sig, short_sig
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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

    def on_reset(self) -> None:
        self._rsi_hist.clear()
        self._stoch_raw.clear()
        self._k_hist.clear()
        self._closes.clear()
        self._prev_close = None
        self._prev_lower = None
        self._prev_upper = None
        self._exit_pending = False
        self._deferred_entry = None
