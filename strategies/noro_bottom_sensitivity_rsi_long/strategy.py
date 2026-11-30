from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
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


STRATEGY_SLUG = "noro-bottom-sensitivity-rsi-long"


class NoroBottomSensitivityRsiLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_oversold: PositiveFloat = 35.0
    rsi_overbought: PositiveFloat = 70.0
    bottom_sensitivity: PositiveInt = 3
    sma_length: PositiveInt = 25
    locomotive_bars: PositiveInt = 3
    use_locomotive: bool = True
    use_pin_bar: bool = True
    use_cvi: bool = True
    use_ucs: bool = True
    use_wvf: bool = True
    use_bottom_rsi: bool = True
    only_red_candles: bool = False
    use_sma_filter: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class NoroBottomSensitivityRsiLong(Strategy):
    """Noro bottom-sensitivity composite score long with RSI gate and exit.

    FMZ index 4067 (The-Multi-Timeframe-Bottom-Reversal-Strategy.md).
    Score bottom patterns (locomotive, pin bar, CVI, UCS, WVF, micro RSI) and
    enter long when ``score >= bottom_sensitivity`` with optional SMA/red-candle
    filters and ``rsi(14) < oversold``. Exit on ``crossunder(rsi(14), overbought)``.
    Long-only. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Changelog 2026-08-18: locomotive pattern requires ``bars`` prior red bars
    (Pine ``bar[1]``..``bar[bars]``), not ``bars-1``.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and exposure gate, percent stop
    from the actual average entry with an exit latch, reduce-only exits.
    """

    def __init__(self, config: NoroBottomSensitivityRsiLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self.signal_bar_type = config.bar_type
        self._sma = SimpleMovingAverage(int(config.sma_length))
        self._entry_rsi = RelativeStrengthIndex(14, ma_type=MovingAverageType.WILDER)
        self._prev_entry_rsi: float | None = None
        self._closes: deque[float] = deque(maxlen=60)
        self._highs: deque[float] = deque(maxlen=60)
        self._lows: deque[float] = deque(maxlen=60)
        self._opens: deque[float] = deque(maxlen=10)
        self._bar_signs: deque[int] = deque(maxlen=6)
        self._wvf_hist: deque[float] = deque(maxlen=55)
        self._hl2_hist: deque[float] = deque(maxlen=5)
        self._atr3_hist: deque[float] = deque(maxlen=5)
        self._cvi_bull_hist: deque[bool] = deque(maxlen=3)
        self._ema_rdiff = ExponentialMovingAverage(3)
        self._ema_diff = ExponentialMovingAverage(3)
        self._ema_rdiff2 = ExponentialMovingAverage(3)
        self._ema_diff2 = ExponentialMovingAverage(3)
        self._ema_smi = ExponentialMovingAverage(3)
        self._mom_hist: deque[float] = deque(maxlen=3)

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
        state = self._advance(bar, trade=True)
        if self._risk_exit(bar):
            return
        if state is None:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long and state["exit"]:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending():
            return
        if not is_long and state["entry"]:
            self._enter(bar.close.as_double())

    def _bottom_score(self, bar: Bar) -> int:
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        score = 0
        cfg = self.config

        if cfg.use_locomotive:
            bars = int(cfg.locomotive_bars)
            if len(self._bar_signs) >= bars + 1:
                signs = list(self._bar_signs)
                loco = signs[-1] == 1
                for i in range(1, bars + 1):
                    if signs[-1 - i] != -1:
                        loco = False
                        break
                if loco:
                    score += 1

        if cfg.use_pin_bar and len(self._opens) >= 2:
            body = abs(close - open_px)
            upshadow = (high - open_px) if open_px > close else (high - close)
            downshadow = (close - low) if open_px > close else (open_px - low)
            prev_open = self._opens[-2]
            prev_close = self._closes[-2]
            prev_body = abs(prev_close - prev_open)
            if prev_open > prev_close and prev_body > body:
                if downshadow > 0.5 * body and downshadow > 2.0 * upshadow:
                    score += 1

        if cfg.use_wvf and len(self._wvf_hist) >= 50:
            wvf = self._wvf_hist[-1]
            window = list(self._wvf_hist)[-20:]
            mid = sum(window) / len(window)
            stdev = sqrt(sum((x - mid) ** 2 for x in window) / len(window))
            upper = mid + 2.0 * stdev
            range_high = max(list(self._wvf_hist)[-50:]) * 0.85
            if wvf >= upper or wvf >= range_high:
                score += 1

        if cfg.use_cvi and len(self._cvi_bull_hist) >= 2:
            bull2 = self._cvi_bull_hist[-2] and not self._cvi_bull_hist[-1]
            if bull2:
                score += 1

        if cfg.use_ucs and len(self._mom_hist) >= 2 and self._ema_smi.initialized:
            smi = float(self._ema_smi.value)
            mom = self._mom_hist[-1]
            mom_prev = self._mom_hist[-2]
            if smi < -35.0 and mom > 0.0 and mom_prev < 0.0:
                score += 1

        if cfg.use_bottom_rsi and len(self._closes) >= 3:
            up = max(close - self._closes[-2], 0.0)
            down = max(self._closes[-2] - close, 0.0)
            if down == 0.0:
                micro_rsi = 100.0
            elif up == 0.0:
                micro_rsi = 0.0
            else:
                micro_rsi = 100.0 - (100.0 / (1.0 + up / down))
            if micro_rsi < 10.0:
                score += 1

        return score

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        hl2 = (high + low) / 2.0

        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)
        self._opens.append(open_px)
        sign = 1 if close > open_px else -1 if close < open_px else 0
        self._bar_signs.append(sign)

        pd = 22
        if len(self._closes) >= pd:
            highest_close = max(list(self._closes)[-pd:])
            wvf = 0.0 if highest_close == 0.0 else ((highest_close - low) / highest_close) * 100.0
            self._wvf_hist.append(wvf)

        self._hl2_hist.append(hl2)
        if len(self._highs) >= 2:
            tr = max(
                high - low,
                abs(high - self._closes[-2]),
                abs(low - self._closes[-2]),
            )
            self._atr3_hist.append(tr)
        if len(self._hl2_hist) >= 3 and len(self._atr3_hist) >= 3:
            val_c = sum(list(self._hl2_hist)[-3:]) / 3.0
            vol = sum(list(self._atr3_hist)[-3:]) / 3.0
            cvi = (close - val_c) / (vol * sqrt(3.0)) if vol > 0.0 else 0.0
            self._cvi_bull_hist.append(cvi <= -0.51)

        if len(self._lows) >= 5 and len(self._highs) >= 5:
            ll = min(list(self._lows)[-5:])
            hh = max(list(self._highs)[-5:])
            diff = hh - ll
            rdiff = close - (hh + ll) / 2.0
            self._ema_rdiff.update_raw(rdiff)
            self._ema_diff.update_raw(diff)
            if self._ema_rdiff.initialized:
                self._ema_rdiff2.update_raw(float(self._ema_rdiff.value))
            if self._ema_diff.initialized:
                self._ema_diff2.update_raw(float(self._ema_diff.value))
            if len(self._closes) >= 4:
                mom = ((close - self._closes[-4]) / self._closes[-4]) * 1000.0
                self._mom_hist.append(mom)
                if self._ema_rdiff2.initialized and self._ema_diff2.initialized:
                    avgrel = float(self._ema_rdiff2.value)
                    avgdiff = float(self._ema_diff2.value)
                    smi = (avgrel / (avgdiff / 2.0) * 100.0) if avgdiff != 0.0 else 0.0
                    self._ema_smi.update_raw(smi)

        self._sma.update_raw(close)
        prev_rsi = self._prev_entry_rsi
        self._entry_rsi.update_raw(close)

        if not self._sma.initialized or not self._entry_rsi.initialized:
            if self._entry_rsi.initialized:
                self._prev_entry_rsi = float(self._entry_rsi.value)
            return None

        score = self._bottom_score(bar)
        sma_val = float(self._sma.value)
        rsi_val = float(self._entry_rsi.value)
        bottom = score >= int(self.config.bottom_sensitivity)
        if self.config.use_sma_filter:
            bottom = bottom and high < sma_val
        if self.config.only_red_candles:
            bottom = bottom and close < open_px

        entry = trade and bottom and rsi_val < float(self.config.rsi_oversold)
        exit_sig = False
        if trade and prev_rsi is not None:
            ob = float(self.config.rsi_overbought)
            exit_sig = prev_rsi >= ob and rsi_val < ob
        self._prev_entry_rsi = rsi_val
        if not trade:
            return None
        return {"entry": entry, "exit": exit_sig}

    def _is_in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )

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
        self._exit_pending = False
        self._sma.reset()
        self._entry_rsi.reset()
        self._prev_entry_rsi = None
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._opens.clear()
        self._bar_signs.clear()
        self._wvf_hist.clear()
        self._hl2_hist.clear()
        self._atr3_hist.clear()
        self._cvi_bull_hist.clear()
        self._ema_rdiff.reset()
        self._ema_diff.reset()
        self._ema_rdiff2.reset()
        self._ema_diff2.reset()
        self._ema_smi.reset()
        self._mom_hist.clear()
