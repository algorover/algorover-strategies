from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class AnchoredVwapCvdDipRipBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    vwap_anchor_period: PositiveInt = 20
    std_dev_mult: PositiveFloat = 2.0
    analysis_period: PositiveInt = 7
    use_vwap_filter: bool = True
    use_cvd_filter: bool = True
    cvd_length: PositiveInt = 20
    dip_move_pct: float = -8.0
    rip_move_pct: float = 8.0
    toggle_signals: bool = False
    tp_percent_of_sl: PositiveFloat = 200.0
    sl_lookback: PositiveInt = 200
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 220


class AnchoredVwapCvdDipRipBracket(Strategy):
    """Anchored VWAP envelope with CVD-filtered dip/rip entries and SL/TP brackets.

    FMZ index 3682 (基于锚定滚动CVDVWAP的信号策略Anchored-Rolling-CVDVWAP-Signal-Strategy.md).
    Pine: anchor VWAP from highest-volume bar in 20 bars; dip on ROC<=-8% with rising
    CVD below AVWAP; rip on ROC>=8% with rising CVD above AVWAP; bracket SL from
    200-bar high/low and TP at 200% of SL distance. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. ``sl_lookback=200`` exceeds the 90-day backtest ingest
    window — bracket levels may stay uninitialized; zero fills are honest.
    """

    def __init__(self, config: AnchoredVwapCvdDipRipBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._bar_index = -1
        self._anchor_bar: int | None = None
        self._avwap_num = 0.0
        self._avwap_den = 0.0
        self._sum_close = 0.0
        self._count_close = 0
        self._sum_dev = 0.0
        self._anchored_vwap = 0.0
        self._volumes: deque[float] = deque(maxlen=int(config.vwap_anchor_period))
        self._closes: deque[float] = deque(maxlen=int(config.analysis_period) + 1)
        self._highs: deque[float] = deque(maxlen=int(config.sl_lookback))
        self._lows: deque[float] = deque(maxlen=int(config.sl_lookback))
        self._vol_sma = SimpleMovingAverage(int(config.cvd_length))
        self._cvd = 0.0
        self._prev_cvd = 0.0
        self._in_trade_track = False
        self._take_long_track = False
        self._take_short_track = False
        self._can_show_long = True
        self._can_show_short = True
        self._trade_entry_price = 0.0
        self._trade_sl = 0.0
        self._trade_tp = 0.0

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
        if state is None:
            return

        dip, rip, show_long, show_short = state
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if self._in_trade_track:
            if self._take_long_track and (low < self._trade_sl or high > self._trade_tp):
                self._exit_tracked()
                is_long = False
            elif self._take_short_track and (high > self._trade_sl or low < self._trade_tp):
                self._exit_tracked()
                is_short = False

        if self._has_pending():
            return

        if show_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not self.portfolio.is_net_short(self.config.instrument_id):
                self._enter(OrderSide.SELL, close)
        if show_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not self.portfolio.is_net_long(self.config.instrument_id):
                self._enter(OrderSide.BUY, close)

        if (dip or rip) and not self._in_trade_track:
            self._in_trade_track = True
            self._take_long_track = rip
            self._take_short_track = dip
            self._trade_entry_price = close
            self._refresh_brackets(dip=dip, rip=rip, close=close)

        if self.config.toggle_signals and not self._in_trade_track:
            self._can_show_long = True
            self._can_show_short = True

    def _exit_tracked(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._in_trade_track = False
        self._take_long_track = False
        self._take_short_track = False
        self._trade_sl = 0.0
        self._trade_tp = 0.0

    def _refresh_brackets(self, *, dip: bool, rip: bool, close: float) -> None:
        if dip and len(self._highs) >= int(self.config.sl_lookback):
            self._trade_sl = max(self._highs)
        elif rip and len(self._lows) >= int(self.config.sl_lookback):
            self._trade_sl = min(self._lows)
        elif not dip and not rip:
            return

        entry = self._trade_entry_price or close
        sl = self._trade_sl
        tp_mult = float(self.config.tp_percent_of_sl) / 100.0
        if dip and sl > entry:
            self._trade_tp = entry - (sl - entry) * tp_mult
        elif rip and sl < entry:
            self._trade_tp = entry + (entry - sl) * tp_mult

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool] | None:
        self._bar_index += 1
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()

        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        self._volumes.append(volume)

        if self._volumes:
            peak = max(self._volumes)
            if volume == peak:
                self._anchor_bar = self._bar_index
                self._avwap_num = (high + low + close) * volume
                self._avwap_den = volume * 3.0
                self._sum_close = 0.0
                self._count_close = 0
                self._sum_dev = 0.0

        if self._anchor_bar is not None and self._bar_index >= self._anchor_bar:
            if self._bar_index == self._anchor_bar:
                pass
            elif self._bar_index > self._anchor_bar:
                self._avwap_num += (high + low + close) * volume
                self._avwap_den += volume * 3.0
                self._sum_close += close
                self._count_close += 1
                mean = self._sum_close / max(self._count_close, 1)
                self._sum_dev += (close - mean) ** 2
            if self._avwap_den > 0.0:
                self._anchored_vwap = self._avwap_num / self._avwap_den

        self._prev_cvd = self._cvd
        self._vol_sma.update_raw(volume)
        if self._vol_sma.initialized:
            self._cvd += volume - float(self._vol_sma.value)

        roc = self._roc()
        cvd_ok = (not self.config.use_cvd_filter) or (self._cvd > self._prev_cvd)
        vwap = self._anchored_vwap
        dip = False
        rip = False
        if roc is not None and cvd_ok and self._anchor_bar is not None:
            dip = roc <= float(self.config.dip_move_pct) and (
                not self.config.use_vwap_filter or close < vwap
            )
            rip = roc >= float(self.config.rip_move_pct) and (
                not self.config.use_vwap_filter or close > vwap
            )

        if dip or rip:
            self._refresh_brackets(dip=dip, rip=rip, close=close)

        if not trade:
            return None

        show_long = rip and (not self.config.toggle_signals or self._can_show_long)
        show_short = dip and (not self.config.toggle_signals or self._can_show_short)
        if self.config.toggle_signals:
            if show_long:
                self._can_show_long = False
            if show_short:
                self._can_show_short = False
        return dip, rip, show_long, show_short

    def _roc(self) -> float | None:
        period = int(self.config.analysis_period)
        if len(self._closes) <= period:
            return None
        current = self._closes[-1]
        prior = self._closes[-1 - period]
        if prior == 0.0:
            return None
        return (current - prior) / prior * 100.0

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
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), price=price, contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved,
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="anchored_vwap_cvd_dip_rip_bracket", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="anchored_vwap_cvd_dip_rip_bracket", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._bar_index = -1
        self._anchor_bar = None
        self._avwap_num = 0.0
        self._avwap_den = 0.0
        self._sum_close = 0.0
        self._count_close = 0
        self._sum_dev = 0.0
        self._anchored_vwap = 0.0
        self._volumes.clear()
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._vol_sma.reset()
        self._cvd = 0.0
        self._prev_cvd = 0.0
        self._in_trade_track = False
        self._take_long_track = False
        self._take_short_track = False
        self._can_show_long = True
        self._can_show_short = True
        self._trade_entry_price = 0.0
        self._trade_sl = 0.0
        self._trade_tp = 0.0
