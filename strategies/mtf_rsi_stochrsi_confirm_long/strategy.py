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


STRATEGY_SLUG = "mtf-rsi-stochrsi-confirm-long"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


class MtfRsiStochrsiConfirmLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    weekly_bar_spec: str = "1-WEEK-LAST-EXTERNAL"
    rsi_length: PositiveInt = 14
    stoch_length: PositiveInt = 14
    smooth_k: PositiveInt = 3
    st_low: PositiveFloat = 5.0
    st_hi: PositiveFloat = 50.0
    rsi_diff: PositiveFloat = 5.0
    rsi_low: PositiveFloat = 30.0
    rsi_hi: PositiveFloat = 60.0
    weekly_rsi_min: PositiveFloat = 45.0
    trigger_duration: PositiveInt = 8
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfRsiStochrsiConfirmLong(Strategy):
    """Daily RSI + StochRSI with weekly RSI filter and validation gates.

    FMZ index 3523 — Multi-Timeframe-RSI-SRSI-Trading-Strategy.md. Long when
    StochRSI/RSI trigger windows pass validation and weekly RSI(14) > 45;
    close long on validated sell trigger. ``request.security(..., \"W\", close)``
    → ``1-WEEK-LAST-EXTERNAL`` feed. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.
    Changelog 2026-08-14: initial port; fix barssince/rsi[n] indexing.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). The source exit is signal based, so
    ``stop_loss_pct`` closes the long when a completed daily low breaches that distance
    from the actual average entry (also after a restart); a net position without a
    strategy position record is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: MtfRsiStochrsiConfirmLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.weekly_bar_type = _derive_bar_type(config.instrument_id, config.weekly_bar_spec)
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._weekly_rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._weekly_rsi_value: float | None = None
        hist = int(config.stoch_length) + int(config.smooth_k) + int(config.trigger_duration) + 5
        self._rsi_hist: deque[float] = deque(maxlen=hist)
        self._k_raw: deque[float] = deque(maxlen=int(config.smooth_k))
        self._k_hist: deque[float] = deque(maxlen=int(config.trigger_duration))
        self._sell_stoch_run = 0
        self._buy_stoch_run = 0
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.weekly_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.weekly_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            if data.bar_type == self.signal_bar_type:
                self._advance_signal(data, trade=False)
            elif data.bar_type == self.weekly_bar_type:
                self._advance_weekly(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.weekly_bar_type:
            self._advance_weekly(bar)
            return
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance_signal(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        risk_hit = is_long and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(is_long):
                return
            is_long = False
        if signals is None:
            return

        buy, sell = signals
        close = bar.close.as_double()

        if is_long and sell:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if self._has_pending():
            return

        if buy and not is_long:
            self._enter(OrderSide.BUY, close)

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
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

    def _advance_weekly(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self._weekly_rsi.update_raw(close)
        if self._weekly_rsi.initialized:
            self._weekly_rsi_value = float(self._weekly_rsi.value) * 100.0

    def _advance_signal(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        self._rsi.update_raw(close)
        if not self._rsi.initialized or self._weekly_rsi_value is None:
            return None

        rsi = float(self._rsi.value) * 100.0
        self._rsi_hist.append(rsi)
        raw = self._raw_stoch()
        if raw is None:
            return None
        self._k_raw.append(raw)
        if len(self._k_raw) < int(self.config.smooth_k):
            return None
        k_vals = list(self._k_raw)[-int(self.config.smooth_k) :]
        k = sum(k_vals) / len(k_vals)
        self._k_hist.append(k)

        tr = int(self.config.trigger_duration)
        if len(self._k_hist) < tr or len(self._rsi_hist) < tr:
            return None

        k_window = list(self._k_hist)[-tr:]
        rsi_window = list(self._rsi_hist)[-tr:]

        sell_stoch = min(k_window) < float(self.config.st_low) or max(rsi_window) < float(
            self.config.rsi_low,
        )
        buy_stoch = (
            min(k_window) > float(self.config.st_hi) or min(rsi_window) > float(self.config.rsi_hi)
        ) and self._weekly_rsi_value > float(self.config.weekly_rsi_min)

        if sell_stoch:
            self._sell_stoch_run += 1
        else:
            self._sell_stoch_run = 0
        if buy_stoch:
            self._buy_stoch_run += 1
        else:
            self._buy_stoch_run = 0

        diff = float(self.config.rsi_diff)
        sell_validation = False
        if sell_stoch and self._sell_stoch_run > 0:
            ll = self._sell_stoch_run
            if len(self._rsi_hist) >= ll + 1:
                rsi_ll = self._rsi_hist[-(ll + 1)]
                rsi_slice = list(self._rsi_hist)[-ll:]
                sell_validation = (
                    max(rsi_slice) > rsi_ll + diff and rsi < rsi_ll
                ) or (rsi < rsi_ll - diff)

        buy_validation = False
        if buy_stoch and self._buy_stoch_run > 0:
            llb = self._buy_stoch_run
            if len(self._rsi_hist) >= llb + 1:
                rsi_llb = self._rsi_hist[-(llb + 1)]
                rsi_slice = list(self._rsi_hist)[-llb:]
                buy_validation = (
                    min(rsi_slice) < rsi_llb - diff and rsi > rsi_llb
                ) or (
                    rsi > float(self.config.rsi_hi)
                    and len(self._rsi_hist) >= tr + 1
                    and rsi - self._rsi_hist[-(tr + 1)] > 0.0
                )

        if not trade:
            return None
        return buy_stoch and buy_validation, sell_stoch and sell_validation

    def _raw_stoch(self) -> float | None:
        period = int(self.config.stoch_length)
        if len(self._rsi_hist) < period:
            return None
        window = list(self._rsi_hist)[-period:]
        lo, hi = min(window), max(window)
        if hi <= lo:
            return 50.0
        return 100.0 * (window[-1] - lo) / (hi - lo)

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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.weekly_bar_type)

    def on_reset(self) -> None:
        self._rsi.reset()
        self._weekly_rsi.reset()
        self._weekly_rsi_value = None
        self._rsi_hist.clear()
        self._k_raw.clear()
        self._k_hist.clear()
        self._sell_stoch_run = 0
        self._buy_stoch_run = 0
        self._exit_pending = False
