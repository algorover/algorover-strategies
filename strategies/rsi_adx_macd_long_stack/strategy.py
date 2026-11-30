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
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-adx-macd-long-stack"


def _rma_step(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    return (prev * (period - 1) + value) / period


class RsiAdxMacdLongStackConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    oversold: PositiveFloat = 30.0
    overbought: PositiveFloat = 70.0
    adx_di_length: PositiveInt = 14
    adx_length: PositiveInt = 14
    adx_threshold: PositiveFloat = 25.0
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    warmup_days: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.39


class RsiAdxMacdLongStack(Strategy):
    """Long-only stacked entries on MACD hist cross, RSI oversold cross, multi exit.

    FMZ index 3271 (基于多指标集成的趋势追踪策略Trend-Following-Strategy-Based-on-Multiple-Indicator-Integration.md).
  Pine Femi: long on MACD histogram cross above 0 or RSI crossunder 30; close all on
  RSI cross above 70 or (ADX cross below 25 AND MACD hist cross below 0 AND close
  cross below upper BB). Multiple Pine entry IDs collapse to one NETTING long.
  Source ``period: 1m`` → ``1-MINUTE-LAST-EXTERNAL``.

    Changelog 2026-08-14: crossover prev snapshots advance on historical bars so warmup
    does not suppress the first post-warmup cross signals.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). The source has no loss exit, so ``stop_loss_pct`` closes the
    long when a completed 1-minute bar low breaches that distance below the actual average
    entry (also after a restart); a net position without a strategy position record is
    closed. Risk exits latch (cancel orders, reduce-only close) until flat with nothing
    pending; no entry on that path. Signal logic is unchanged: the 0-1 Nautilus RSI is still
    compared with the 0-100 oversold/overbought levels (see Manifest limitations).
    """

    def __init__(self, config: RsiAdxMacdLongStackConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal))
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._plus_rma: float | None = None
        self._minus_rma: float | None = None
        self._tr_rma: float | None = None
        self._adx_rma: float | None = None
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self._prev_rsi: float | None = None
        self._prev_hist: float | None = None
        self._prev_adx: float | None = None
        self._prev_upper: float | None = None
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
        long_sig, close_all = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        risk_hit = is_long and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(is_long):
                return
            is_long = False
        if self._has_pending():
            return
        close = bar.close.as_double()
        if close_all and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if long_sig and not is_long:
            self._enter(OrderSide.BUY, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_close = self._prev_close
        prev_high = self._prev_high
        prev_low = self._prev_low

        self._rsi.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        macd_line = 0.0
        if self._macd_fast.initialized and self._macd_slow.initialized:
            macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
            self._macd_signal.update_raw(macd_line)
        hist = macd_line - float(self._macd_signal.value) if self._macd_signal.initialized else 0.0

        adx_val = self._update_adx(high, low, close, prev_high, prev_low, prev_close)
        upper = self._upper_bb(close)

        long_sig = False
        close_all = False
        if self._rsi.initialized:
            rsi_val = float(self._rsi.value)
            prev_rsi = self._prev_rsi
            prev_hist = self._prev_hist
            if trade:
                if prev_rsi is not None:
                    rsi_cross_ob = prev_rsi <= float(self.config.overbought) < rsi_val
                    rsi_cross_os = prev_rsi >= float(self.config.oversold) > rsi_val
                else:
                    rsi_cross_ob = rsi_cross_os = False
                if prev_hist is not None:
                    hist_cross_up = prev_hist <= 0.0 < hist
                    hist_cross_dn = prev_hist >= 0.0 > hist
                else:
                    hist_cross_up = hist_cross_dn = False

                adx_cross_dn = (
                    self._prev_adx is not None
                    and adx_val is not None
                    and self._prev_adx >= float(self.config.adx_threshold) > adx_val
                )
                bb_cross_dn = (
                    self._prev_upper is not None
                    and upper is not None
                    and prev_close is not None
                    and prev_close >= self._prev_upper > close
                )

                long_sig = hist_cross_up or rsi_cross_os
                close_all = rsi_cross_ob or (adx_cross_dn and hist_cross_dn and bb_cross_dn)

            self._prev_rsi = rsi_val
            self._prev_hist = hist
            if adx_val is not None:
                self._prev_adx = adx_val
            if upper is not None:
                self._prev_upper = upper

        self._prev_close = close
        self._prev_high = high
        self._prev_low = low
        return long_sig, close_all

    def _update_adx(
        self,
        high: float,
        low: float,
        close: float,
        prev_high: float | None,
        prev_low: float | None,
        prev_close: float | None,
    ) -> float | None:
        if prev_high is None or prev_low is None or prev_close is None:
            return None
        up = high - prev_high
        down = prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        di_len = int(self.config.adx_di_length)
        self._tr_rma = _rma_step(self._tr_rma, tr, di_len)
        self._plus_rma = _rma_step(self._plus_rma, plus_dm, di_len)
        self._minus_rma = _rma_step(self._minus_rma, minus_dm, di_len)
        if self._tr_rma is None or self._tr_rma == 0.0:
            return None
        plus = 100.0 * self._plus_rma / self._tr_rma
        minus = 100.0 * self._minus_rma / self._tr_rma
        denom = plus + minus
        dx = 100.0 * abs(plus - minus) / (denom if denom else 1.0)
        adx_len = int(self.config.adx_length)
        self._adx_rma = _rma_step(self._adx_rma, dx, adx_len)
        return self._adx_rma

    def _upper_bb(self, close: float) -> float | None:
        self._closes.append(close)
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        basis = sum(window) / length
        var = sum((x - basis) ** 2 for x in window) / length
        dev = float(self.config.bb_mult) * (var ** 0.5)
        return basis + dev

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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._rsi.reset()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._closes.clear()
        self._plus_rma = None
        self._minus_rma = None
        self._tr_rma = None
        self._adx_rma = None
        self._prev_high = None
        self._prev_low = None
        self._prev_close = None
        self._prev_rsi = None
        self._prev_hist = None
        self._prev_adx = None
        self._prev_upper = None
