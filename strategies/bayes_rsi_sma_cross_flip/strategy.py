from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class BayesRsiSmaCrossFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    period: PositiveInt = 30
    movement_thresh: PositiveFloat = 1.003
    look_range: PositiveInt = 7
    rsi_jump: PositiveInt = 8
    bayes_sma_length: PositiveInt = 3
    rsi_length: PositiveInt = 14
    warmup_days: PositiveInt = 90


class BayesRsiSmaCrossFlip(Strategy):
    """Bayesian close-up / RSI-jump probability SMA cross long-short flip.

    FMZ index 4549 (应用贝叶斯条件判断的RSI交易策略Bayesian-Condition-RSI-Trading-Strategy.md).
    Executable Pine: ``rsi(open, 14)``; rolling ``period=30`` counts of
    ``close[i]/close[i+r]`` vs ``movement_thresh`` plus RSI jump ``RSIT``;
    ``bayes`` / ``bayesS`` SMA(3) crosses. Long on ``crossover(bayes, SN1)``,
    short on ``crossunder(bayesS, SN2)``; independent ``strategy.entry`` so a
    same-bar short overwrites long. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    ``notional_fraction`` replaces unspecified Pine qty.
    """

    def __init__(self, config: BayesRsiSmaCrossFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        hist_len = int(config.period) + int(config.look_range) + 5
        self._closes: deque[float] = deque(maxlen=hist_len)
        self._rsi_hist: deque[float] = deque(maxlen=hist_len)
        self._sn1 = SimpleMovingAverage(int(config.bayes_sma_length))
        self._sn2 = SimpleMovingAverage(int(config.bayes_sma_length))
        self._bayes: float | None = None
        self._bayes_s: float | None = None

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
        long_sig, short_sig = self._advance(bar, trade=True)
        if self._has_pending():
            return
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if long_sig:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_long:
                self._enter(OrderSide.BUY, close)
            is_long = True
            is_short = False
        if short_sig:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_short:
                self._enter(OrderSide.SELL, close)

    def _at(self, hist: deque[float], index: int) -> float:
        return hist[-1 - index]

    def _compute_bayes(self) -> tuple[float, float] | None:
        period = int(self.config.period)
        look = int(self.config.look_range)
        jump = float(self.config.rsi_jump)
        thresh = float(self.config.movement_thresh)
        down_thresh = 2.0 - thresh
        need_close = period + look
        need_rsi = period + look + 2
        if len(self._closes) <= need_close or len(self._rsi_hist) <= need_rsi:
            return None
        countup = 1
        countdn = 1
        countup_s = 1
        countdn_s = 1
        countup2 = 1
        countup3 = 1
        countup2_s = 1
        countup3_s = 1
        for i in range(period, 0, -1):
            ratio = self._at(self._closes, i) / self._at(self._closes, i + look)
            if ratio > thresh:
                countup += 1
            else:
                countdn += 1
            if ratio < down_thresh:
                countup_s += 1
            else:
                countdn_s += 1
            rsi_a = self._at(self._rsi_hist, i + look + 1)
            rsi_b = self._at(self._rsi_hist, i + look + 2)
            if ratio > thresh and rsi_a > rsi_b + jump:
                countup2 += 1
            else:
                countup3 += 1
            if ratio < down_thresh and rsi_a < rsi_b - jump:
                countup2_s += 1
            else:
                countup3_s += 1
        p = float(period)
        countupb = countup / p
        countdnb = countdn / p
        countup2b = countup2 / p
        countup3b = countup3 / p
        countupb_s = countup_s / p
        countdnb_s = countdn_s / p
        countup2b_s = countup2_s / p
        countup3b_s = countup3_s / p
        den = (countupb * countup2b) + (countdnb * countup3b)
        den_s = (countupb_s * countup2b_s) + (countdnb_s * countup3b_s)
        if den == 0.0 or den_s == 0.0:
            return None
        bayes = ((countupb * countup2b) / den) * 100.0
        bayes_s = ((countupb_s * countup2b_s) / den_s) * 100.0
        return bayes, bayes_s

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        prev_bayes = self._bayes
        prev_bayes_s = self._bayes_s
        prev_sn1 = float(self._sn1.value) if self._sn1.initialized else None
        prev_sn2 = float(self._sn2.value) if self._sn2.initialized else None

        self._rsi.update_raw(bar.open.as_double())
        self._closes.append(bar.close.as_double())
        if not self._rsi.initialized:
            return False, False
        self._rsi_hist.append(float(self._rsi.value))

        computed = self._compute_bayes()
        if computed is None:
            return False, False
        bayes, bayes_s = computed
        self._sn1.update_raw(bayes)
        self._sn2.update_raw(bayes_s)
        self._bayes = bayes
        self._bayes_s = bayes_s
        if not trade:
            return False, False
        if (
            prev_bayes is None
            or prev_bayes_s is None
            or prev_sn1 is None
            or prev_sn2 is None
            or not self._sn1.initialized
            or not self._sn2.initialized
        ):
            return False, False
        sn1 = float(self._sn1.value)
        sn2 = float(self._sn2.value)
        long_sig = _crossed_over(prev_bayes, prev_sn1, bayes, sn1)
        short_sig = _crossed_under(prev_bayes_s, prev_sn2, bayes_s, sn2)
        return long_sig, short_sig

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
        assert self.instrument is not None
        try:
            current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(
                self,
                price,
            )
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bayes-rsi-sma-cross-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bayes-rsi-sma-cross-flip",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._rsi.reset()
        self._closes.clear()
        self._rsi_hist.clear()
        self._sn1.reset()
        self._sn2.reset()
        self._bayes = None
        self._bayes_s = None
