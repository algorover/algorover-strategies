from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class AtrBullFlagTimedLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 10
    sma_period: PositiveInt = 10
    atr_body_mult: PositiveFloat = 3.0
    flag_depth_pct: PositiveFloat = 33.0
    exit_after_bars: PositiveInt = 6
    warmup_days: PositiveInt = 30


class AtrBullFlagTimedLong(Strategy):
    """ATR bull-flag pattern long with timed exit.

    FMZ index 4699 (Bull-Flag-Breakout-Strategy.md). Pine flagpole variants use
    rising closes plus body exceeding ``ATR[1] * 3``; three post-pole bars must
    consolidate within the top third of pole height; ``strategy.close`` when
    ``barssince(bull_flag) == 6``. Long only. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``.

    Changelog 2026-08-19: initial port.
    """

    def __init__(self, config: AtrBullFlagTimedLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._atr = AverageTrueRange(int(config.atr_period))
        self._sma = SimpleMovingAverage(int(config.sma_period))
        self._opens: deque[float] = deque(maxlen=4)
        self._closes: deque[float] = deque(maxlen=4)
        self._prev_atr: float | None = None
        self._prev_sma: float | None = None
        self._pole_top: float | None = None
        self._flagpole_hist: deque[bool] = deque(maxlen=4)
        self._flag1_hist: deque[bool] = deque(maxlen=3)
        self._flag2_hist: deque[bool] = deque(maxlen=3)
        self._flag3_hist: deque[bool] = deque(maxlen=3)
        self._bars_since_bull_flag: int | None = None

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
        bull_flag = self._advance(bar, trade=True)
        if self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long and self._bars_since_bull_flag == int(self.config.exit_after_bars):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._bars_since_bull_flag = None
            is_long = False

        if bull_flag and not is_long:
            self._enter(bar.close.as_double())
            self._bars_since_bull_flag = 0

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        prev_atr = self._prev_atr
        prev_sma = self._prev_sma
        prev_close = self._closes[-1] if self._closes else None
        prev_open_1 = self._opens[-2] if len(self._opens) >= 2 else None
        prev_open_2 = self._opens[-3] if len(self._opens) >= 3 else None
        prev_close_1 = self._closes[-2] if len(self._closes) >= 2 else None
        prev_close_2 = self._closes[-3] if len(self._closes) >= 3 else None

        self._atr.update_raw(high, low, close)
        self._sma.update_raw(close)

        flagpole = False
        if prev_atr is not None and prev_close is not None:
            body = close - open_px
            flagpole1 = close > prev_close and body > prev_atr * float(self.config.atr_body_mult)
            flagpole2 = (
                prev_close_1 is not None
                and close > prev_close
                and prev_close > prev_close_1
                and prev_open_1 is not None
                and (close - prev_open_1) > prev_atr * float(self.config.atr_body_mult)
            )
            flagpole3 = (
                prev_close_1 is not None
                and prev_close_2 is not None
                and close > prev_close
                and prev_close > prev_close_1
                and prev_close_1 > prev_close_2
                and prev_open_2 is not None
                and (close - prev_open_2) > prev_atr * float(self.config.atr_body_mult)
            )
            flagpole = flagpole1 or flagpole2 or flagpole3
            if flagpole:
                self._pole_top = close

        self._flagpole_hist.append(flagpole)
        after_pole_1 = len(self._flagpole_hist) >= 2 and self._flagpole_hist[-2]
        after_pole_2 = len(self._flagpole_hist) >= 3 and self._flagpole_hist[-3]
        after_pole_3 = len(self._flagpole_hist) >= 4 and self._flagpole_hist[-4]

        flag1 = flag2 = flag3 = False
        if (
            self._pole_top is not None
            and prev_sma is not None
            and prev_sma > 0.0
        ):
            pole_height = self._pole_top - prev_sma
            if pole_height > 0.0:
                flag_bottom = self._pole_top - (
                    float(self.config.flag_depth_pct) / 100.0 * pole_height
                )

                def _in_flag_range(px: float) -> bool:
                    return flag_bottom <= px <= self._pole_top  # type: ignore[operator]

                flag1 = after_pole_1 and _in_flag_range(open_px) and _in_flag_range(close)
                flag2 = after_pole_2 and _in_flag_range(open_px) and _in_flag_range(close)
                flag3 = after_pole_3 and _in_flag_range(open_px) and _in_flag_range(close)

        bull_flag = (
            flag3
            and len(self._flag2_hist) >= 1
            and self._flag2_hist[-1]
            and len(self._flag1_hist) >= 2
            and self._flag1_hist[-2]
        )
        self._flag1_hist.append(flag1)
        self._flag2_hist.append(flag2)
        self._flag3_hist.append(flag3)

        if self._bars_since_bull_flag is not None:
            self._bars_since_bull_flag += 1

        self._opens.append(open_px)
        self._closes.append(close)
        if self._atr.initialized:
            self._prev_atr = self._atr.value
        if self._sma.initialized:
            self._prev_sma = self._sma.value

        if not trade:
            return False
        return bull_flag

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
        assert self.instrument is not None
        current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
        try:
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price, contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity, current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="atr-bull-flag-timed-long", error=exc, instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="atr-bull-flag-timed-long",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "actual_notional": minimums.actual_notional,
                "quantity": quantity.as_double(),
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._atr.reset()
        self._sma.reset()
        self._opens.clear()
        self._closes.clear()
        self._prev_atr = None
        self._prev_sma = None
        self._pole_top = None
        self._flagpole_hist.clear()
        self._flag1_hist.clear()
        self._flag2_hist.clear()
        self._flag3_hist.clear()
        self._bars_since_bull_flag = None
