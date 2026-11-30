from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _PineRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._pending: list[float] = []

    def update(self, src: float) -> float | None:
        if self.value is None:
            self._pending.append(src)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            return self.value
        self.value = ((self.length - 1) * self.value + src) / self.length
        return self.value

    def reset(self) -> None:
        self.value = None
        self._pending.clear()


def _rsi_from_up_down(up: float, down: float) -> float:
    if down == 0.0:
        return 100.0
    if up == 0.0:
        return 0.0
    return 100.0 - (100.0 / (1.0 + up / down))


STRATEGY_SLUG = "rsi-mf-cci-stoch-consensus-long"


class RsiMfCciStochConsensusLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 100
    smooth_k: PositiveInt = 1
    smooth_d: PositiveInt = 1
    long_rsi_min: PositiveFloat = 50.0
    long_mf_min: PositiveFloat = 50.0
    long_cci_min: PositiveFloat = 50.0
    exit_rsi_max: PositiveFloat = 49.0
    exit_mf_max: PositiveFloat = 49.0
    exit_cci_max: float = 0.0
    stoch_mid: PositiveFloat = 50.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.4


class RsiMfCciStochConsensusLong(Strategy):
    """Multi-indicator consensus long with RSI, MF, CCI, and Stoch RSI.

    FMZ index 3903 (Multi-indicator-Crossover-Strong-Trend-Tracking-Strategy.md).
    Long when RSI, MF, and CCI exceed 50 and Stoch RSI K or D exceed 50; close when
    RSI/MF below 49, CCI below 0, and K or D below 50. Short entry is commented out
    in Pine. Source ``basePeriod: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and exposure gate; added a
    ``stop_loss_pct`` percent stop from the actual average entry on completed bars with an
    exit latch (not in the source); reduce-only exits.
    """

    def __init__(self, config: RsiMfCciStochConsensusLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_equivalent_leverage is None or config.max_equivalent_leverage <= 0.0:
            raise ValueError("max_equivalent_leverage must be positive")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        length = int(config.length)
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self.signal_bar_type = config.bar_type
        self._src_hist: deque[float] = deque(maxlen=length + 2)
        self._vol_hist: deque[float] = deque(maxlen=length + 2)
        self._upper_terms: deque[float] = deque(maxlen=length)
        self._lower_terms: deque[float] = deque(maxlen=length)
        self._rsi_up = _PineRma(length)
        self._rsi_down = _PineRma(length)
        self._rsi1_hist: deque[float] = deque(maxlen=length + 4)
        self._k_hist: deque[float] = deque(maxlen=int(config.smooth_k) + 2)
        self._d_hist: deque[float] = deque(maxlen=int(config.smooth_d) + 2)
        self._prev_src: float | None = None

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
        if self._risk_exit(bar):
            return
        if signals is None or self._has_pending():
            return
        long_sig, exit_sig = signals
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if exit_sig and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if long_sig and not is_long:
            self._enter(bar.close.as_double())

    def _mf_rsi(self) -> float | None:
        if len(self._upper_terms) < self._upper_terms.maxlen:
            return None
        upper = sum(self._upper_terms)
        lower = sum(self._lower_terms)
        return _rsi_from_up_down(upper, lower)

    def _standard_rsi(self) -> float | None:
        if self._rsi_up.value is None or self._rsi_down.value is None:
            return None
        return _rsi_from_up_down(float(self._rsi_up.value), float(self._rsi_down.value))

    def _cci(self, src: float) -> float | None:
        length = int(self.config.length)
        if len(self._src_hist) < length:
            return None
        window = list(self._src_hist)[-length:]
        ma = sum(window) / length
        dev = (sum((x - ma) ** 2 for x in window) / length) ** 0.5
        if dev == 0.0:
            return 0.0
        return (src - ma) / (0.015 * dev)

    def _stoch_k_d(self) -> tuple[float | None, float | None]:
        length = int(self.config.length)
        if len(self._rsi1_hist) < length:
            return None, None
        window = list(self._rsi1_hist)[-length:]
        lo = min(window)
        hi = max(window)
        rsi1 = window[-1]
        raw_k = 50.0 if hi == lo else 100.0 * (rsi1 - lo) / (hi - lo)
        self._k_hist.append(raw_k)
        smooth_k = int(self.config.smooth_k)
        smooth_d = int(self.config.smooth_d)
        if len(self._k_hist) < smooth_k:
            return None, None
        k = sum(list(self._k_hist)[-smooth_k:]) / smooth_k
        self._d_hist.append(k)
        if len(self._d_hist) < smooth_d:
            return k, None
        d = sum(list(self._d_hist)[-smooth_d:]) / smooth_d
        return k, d

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        src = (high + low + close) / 3.0
        volume = bar.volume.as_double()
        change = 0.0 if self._prev_src is None else src - self._prev_src
        self._prev_src = src

        upper_term = volume * src if change > 0.0 else 0.0
        lower_term = volume * src if change < 0.0 else 0.0
        self._upper_terms.append(upper_term)
        self._lower_terms.append(lower_term)

        self._rsi_up.update(max(change, 0.0))
        self._rsi_down.update(max(-change, 0.0))
        self._src_hist.append(src)
        self._vol_hist.append(volume)

        rsi = self._standard_rsi()
        mf = self._mf_rsi()
        cci = self._cci(src)
        if rsi is not None:
            self._rsi1_hist.append(rsi)
        k, d = self._stoch_k_d()
        if rsi is None or mf is None or cci is None or k is None or d is None:
            return None

        mid = float(self.config.stoch_mid)
        long_sig = (
            rsi > float(self.config.long_rsi_min)
            and mf > float(self.config.long_mf_min)
            and cci > float(self.config.long_cci_min)
            and (k > mid or d > mid)
        )
        exit_sig = (
            rsi < float(self.config.exit_rsi_max)
            and mf < float(self.config.exit_mf_max)
            and cci < float(self.config.exit_cci_max)
            and (k < mid or d < mid)
        )
        if not trade:
            return False, False
        return long_sig, exit_sig

    def _risk_exit(self, bar: Bar) -> bool:
        """Run the percent stop and exit latch; True while the exit is still in progress."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, checked on a completed bar."""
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
        self._exit_pending = False
        self._src_hist.clear()
        self._vol_hist.clear()
        self._upper_terms.clear()
        self._lower_terms.clear()
        self._rsi_up.reset()
        self._rsi_down.reset()
        self._rsi1_hist.clear()
        self._k_hist.clear()
        self._d_hist.clear()
        self._prev_src = None
