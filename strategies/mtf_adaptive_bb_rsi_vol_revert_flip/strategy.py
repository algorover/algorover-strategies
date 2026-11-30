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
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "mtf-adaptive-bb-rsi-vol-revert-flip"


class _WilderAverage:
    def __init__(self, period: int) -> None:
        self.period = period
        self.seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.period:
                self.value = sum(self.seed) / self.period
            return self.value
        self.value = (self.value * (self.period - 1) + value) / self.period
        return self.value


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self._gain = _WilderAverage(period)
        self._loss = _WilderAverage(period)
        self._prev: float | None = None
        self.value = 50.0
        self.initialized = False

    def update(self, close: float) -> None:
        if self._prev is None:
            self._prev = close
            return
        change = close - self._prev
        self._prev = close
        gain_avg = self._gain.update(max(change, 0.0))
        loss_avg = self._loss.update(max(-change, 0.0))
        if gain_avg is None or loss_avg is None:
            return
        self.initialized = True
        if loss_avg == 0.0:
            self.value = 100.0 if gain_avg > 0.0 else 50.0
        else:
            rs = gain_avg / loss_avg
            self.value = 100.0 - 100.0 / (1.0 + rs)


class MtfAdaptiveBbRsiVolRevertFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf_bar_spec: str = "1-DAY-LAST-EXTERNAL"
    ma_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    rsi_length: PositiveInt = 14
    rsi_oversold: PositiveFloat = 30.0
    rsi_overbought: PositiveFloat = 70.0
    vol_threshold: PositiveFloat = 1.5
    atr_period: PositiveInt = 14
    max_normalized_atr: PositiveFloat = 0.03
    use_higher_tf: bool = True
    stop_loss_band_pct: PositiveFloat = 0.05
    exit_rsi_long: PositiveFloat = 60.0
    exit_rsi_short: PositiveFloat = 40.0
    warmup_days: PositiveInt = 90
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfAdaptiveBbRsiVolRevertFlip(Strategy):
    """Adaptive BB/RSI mean reversion with volume and daily HTF filter.

    FMZ index 4100 (Multi-Timeframe-Adaptive-Mean-Reversion-with-Volume-Analysis-Strategy.md).
    Executable Pine ``period: 1h``; ``higher_tf=D`` via ``request.security`` → native
    ``1-DAY-LAST-EXTERNAL``. Long below lower BB with oversold RSI, volume spike, daily
    trend >= 0, and normalized ATR < 0.03; short symmetric. Exit on SMA cross or RSI
    neutral band or band stop-loss pct. Source TF 1h → ``1-HOUR-LAST-EXTERNAL``.
    2026-08-18 review: ``higher_trend`` compares signal-bar close to daily SMA (Pine
    ``close > higher_sma``), not daily close to daily SMA.

    Strategy Refactor V3: opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). A signal exit or reversal closes reduce-only
    first; a same-bar entry opens only in ``on_position_closed`` once flat with nothing
    pending. The band-relative stop is re-anchored every bar, so the added
    ``stop_loss_pct`` closes when a completed bar breaches that distance from the actual
    average entry (so it also covers a restart); a net position without a strategy
    position record is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: MtfAdaptiveBbRsiVolRevertFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.htf_bar_type = BarType.from_str(f"{config.instrument_id}-{config.htf_bar_spec}")
        self._closes: deque[float] = deque(maxlen=int(config.ma_length))
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._htf_rsi = _WilderRsi(int(config.rsi_length))
        self._htf_closes: deque[float] = deque(maxlen=int(config.ma_length))
        self._vol_sma = SimpleMovingAverage(int(config.ma_length))
        self._atr = _WilderAverage(int(config.atr_period))
        self._prev_close: float | None = None
        self._htf_sma = 0.0
        self._htf_sma_ready = False
        self._lower_band = 0.0
        self._upper_band = 0.0
        self._sma = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.htf_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.htf_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.htf_bar_type:
            self._advance_htf(data.close.as_double())
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.htf_bar_type:
            self._advance_htf(bar.close.as_double())
            return
        if bar.bar_type != self.signal_bar_type:
            return

        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        long_sig, short_sig, exit_long, exit_short = self._advance(bar, trade=True)

        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if (is_long and exit_long) or (is_short and exit_short):
            # Signal exit; a same-bar entry opens only once flat with nothing pending.
            side = OrderSide.BUY if long_sig else OrderSide.SELL if short_sig else None
            if side is not None and not self._has_pending():
                self._flip(side, close)
            else:
                self.close_all_positions(trade_id, reduce_only=True)
            return

        if self._has_pending():
            return
        if long_sig and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif short_sig and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _advance_htf(self, close: float) -> None:
        self._htf_rsi.update(close)
        self._htf_closes.append(close)
        if len(self._htf_closes) >= int(self.config.ma_length):
            self._htf_sma = sum(self._htf_closes) / len(self._htf_closes)
            self._htf_sma_ready = True

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool]:
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        self._closes.append(close)
        self._rsi.update(close)
        self._vol_sma.update_raw(volume)
        high = bar.high.as_double()
        low = bar.low.as_double()
        atr_val = self._atr.update(max(high - low, abs(high - (self._prev_close or close)), abs(low - (self._prev_close or close))))
        self._prev_close = close

        long_sig = short_sig = exit_long = exit_short = False
        if len(self._closes) < int(self.config.ma_length) or not self._rsi.initialized:
            return long_sig, short_sig, exit_long, exit_short
        if atr_val is None or not self._vol_sma.initialized:
            return long_sig, short_sig, exit_long, exit_short

        seq = list(self._closes)
        sma = sum(seq) / len(seq)
        self._sma = sma
        variance = sum((x - sma) ** 2 for x in seq) / len(seq)
        stdev = sqrt(variance)
        upper = sma + float(self.config.bb_mult) * stdev
        lower = sma - float(self.config.bb_mult) * stdev
        self._upper_band = upper
        self._lower_band = lower
        norm_atr = atr_val / close if close > 0.0 else 0.0
        vol_ratio = volume / float(self._vol_sma.value) if float(self._vol_sma.value) > 0.0 else 0.0
        dyn_os = 30.0 + int(10.0 * norm_atr)
        dyn_ob = 70.0 - int(10.0 * norm_atr)
        rsi_val = self._rsi.value
        use_htf = self.config.use_higher_tf
        os_thresh = min(float(self.config.rsi_oversold), dyn_os) if use_htf else float(self.config.rsi_oversold)
        ob_thresh = max(float(self.config.rsi_overbought), dyn_ob) if use_htf else float(self.config.rsi_overbought)
        if use_htf and self._htf_sma_ready:
            htf_trend = 1 if close > self._htf_sma else -1 if close < self._htf_sma else 0
        else:
            htf_trend = 0
        htf_ok_long = htf_trend >= 0 if use_htf else True
        htf_ok_short = htf_trend <= 0 if use_htf else True
        vol_ok = norm_atr < float(self.config.max_normalized_atr)

        if trade:
            long_sig = (
                close < lower
                and rsi_val < os_thresh
                and vol_ratio > float(self.config.vol_threshold)
                and htf_ok_long
                and vol_ok
            )
            short_sig = (
                close > upper
                and rsi_val > ob_thresh
                and vol_ratio > float(self.config.vol_threshold)
                and htf_ok_short
                and vol_ok
            )
            exit_long = close > sma or rsi_val > float(self.config.exit_rsi_long) or close < lower * (1.0 - float(self.config.stop_loss_band_pct))
            exit_short = close < sma or rsi_val < float(self.config.exit_rsi_short) or close > upper * (1.0 + float(self.config.stop_loss_band_pct))

        return long_sig, short_sig, exit_long, exit_short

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

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.htf_bar_type)
