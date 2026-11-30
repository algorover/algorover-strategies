from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class RocPaDcaLongConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    leverage: PositiveFloat = 1.0
    port_pct: PositiveFloat = 20.0
    take_profit_pct: PositiveFloat = 2.5
    stop_loss_pct: PositiveFloat = 2.5
    layer2_pct: PositiveFloat = 2.0
    layer3_pct: PositiveFloat = 5.0
    layer4_pct: PositiveFloat = 9.0
    roc_open_lookback: PositiveInt = 3
    roc_open_threshold_pct: PositiveFloat = 0.5
    entry_limit_pct: PositiveFloat = 0.5
    entry_time_bars: PositiveInt = 3
    min_drop_pct: PositiveFloat = 0.8
    roc_close_lookback: PositiveInt = 3
    roc_close_threshold_pct: PositiveFloat = 0.8
    close_limit_pct: PositiveFloat = 1.7
    close_time_bars: PositiveInt = 3
    notional_fraction: PositiveFloat = 0.20
    warmup_days: PositiveInt = 60


class RocPaDcaLong(Strategy):
    """ROC threshold long with optional DCA layers (long-only).

    FMZ index 3015 (Price-Change-Average-Pricing-Strategy-Based-on-Quantitative-Indicators.md).
    Executable Pine ROC_PA_Strategy: long-only entries on crossunder into a
    time-limited ROC entry threshold; up to four scale-in layers at percent
    discounts; exits via stop, take-profit, or ROC close threshold. Source
    backtest period 1d; bar_type 1-DAY-LAST-EXTERNAL. Pine limit pyramiding
    legs are approximated with bar low touching layer prices. ``notional_fraction``
    is the first-layer equity fraction; add-on layers use fixed fractions of
    cycle-start equity (0.25/0.33/0.50 of remaining slots). Logic review
    2026-08-13: SL/TP/close-line exits only after ``rocTrigger_CL`` arms the
    Pine ``strategy.exit`` (no always-on stop before close ROC setup).
    """

    def __init__(self, config: RocPaDcaLongConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=64)
        self._opens: deque[float] = deque(maxlen=64)
        self._lows: deque[float] = deque(maxlen=64)
        self._highs: deque[float] = deque(maxlen=64)
        self._setup_long = False
        self._open_line: float | None = None
        self._open_line_bars_left = 0
        self._setup_close = False
        self._close_line: float | None = None
        self._close_line_bars_left = 0
        self._layers_filled = 0
        self._layer_prices: list[float] = []
        self._cycle_equity: float | None = None
        self._prev_close: float | None = None
        self._prev_open_line: float | None = None
        self._exit_armed = False
        self._armed_close_line: float | None = None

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
            self._on_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._on_bar(bar, trade=True)

    def _on_bar(self, bar: Bar, *, trade: bool) -> None:
        o = bar.open.as_double()
        h = bar.high.as_double()
        l = bar.low.as_double()
        c = bar.close.as_double()
        self._opens.append(o)
        self._highs.append(h)
        self._lows.append(l)
        self._closes.append(c)

        lb = int(self.config.roc_open_lookback)
        if len(self._closes) <= lb:
            self._prev_close = c
            return

        roc = self._closes[-lb - 1] - (c / 100.0 * self.config.roc_open_threshold_pct)
        roc_trigger = (o > roc and c < roc) or (o < roc and c < roc)

        if roc_trigger and not self._setup_long:
            drop = (o - l) / (o / 100.0) if o > 0 else 0.0
            if drop > 0 or (o < roc and c < roc):
                self._open_line = l - (c / 100.0 * self.config.entry_limit_pct)
            else:
                self._open_line = roc - (c / 100.0 * self.config.entry_limit_pct)
            self._setup_long = True
            self._open_line_bars_left = int(self.config.entry_time_bars)

        if self._open_line_bars_left > 0:
            self._open_line_bars_left -= 1
        elif self._setup_long:
            self._setup_long = False
            self._open_line = None

        roc_trigger_cl = False
        lb_c = int(self.config.roc_close_lookback)
        if len(self._closes) > lb_c:
            roc_cl = self._closes[-lb_c - 1] + (c / 100.0 * self.config.roc_close_threshold_pct)
            roc_trigger_cl = (o < roc_cl and c > roc_cl) or (o > roc_cl and c > roc_cl)
            if roc_trigger_cl and not self._setup_close:
                rise = (h - o) / (o / 100.0) if o > 0 else 0.0
                if rise > 0 or (o > roc_cl and c > roc_cl):
                    self._close_line = h + (c / 100.0 * self.config.close_limit_pct)
                else:
                    self._close_line = roc_cl + (c / 100.0 * self.config.close_limit_pct)
                self._setup_close = True
                self._close_line_bars_left = int(self.config.close_time_bars)

        if self._close_line_bars_left > 0:
            self._close_line_bars_left -= 1
        elif self._setup_close:
            self._setup_close = False
            self._close_line = None

        if not trade or self._has_pending():
            self._prev_close = c
            self._prev_open_line = self._open_line
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        min_thres = ((o - c) / (o / 100.0) > self.config.min_drop_pct) if o > 0 else False

        open_long = (
            self._open_line is not None
            and self._prev_open_line is not None
            and self._prev_close is not None
            and crossed_under(self._prev_close, self._prev_open_line, c, self._open_line)
            and not is_long
            and min_thres
        )

        if open_long:
            self._start_cycle(c)
            self._enter_layer(0, c)

        if is_long:
            if roc_trigger_cl:
                self._exit_armed = True
                if self._close_line is not None:
                    self._armed_close_line = self._close_line
            self._maybe_add_layers(l, c)
            if self._exit_armed:
                self._manage_exit(h, c)

        self._prev_close = c
        self._prev_open_line = self._open_line

    def _start_cycle(self, close: float) -> None:
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        balance = account.balance_total(self.instrument.settlement_currency) if account else None
        self._cycle_equity = balance.as_double() if balance else None
        self._layers_filled = 0
        self._layer_prices = [
            close,
            close - (close / 100.0 * self.config.layer2_pct),
            close - (close / 100.0 * self.config.layer3_pct),
            close - (close / 100.0 * self.config.layer4_pct),
        ]

    def _reset_cycle(self) -> None:
        self._layers_filled = 0
        self._layer_prices = []
        self._cycle_equity = None
        self._exit_armed = False
        self._armed_close_line = None
        self.cancel_all_orders(self.config.instrument_id)

    def _maybe_add_layers(self, low: float, close: float) -> None:
        if not self._layer_prices or self._layers_filled >= 3:
            return
        target_idx = self._layers_filled + 1
        if target_idx >= len(self._layer_prices):
            return
        if low <= self._layer_prices[target_idx]:
            self._enter_layer(target_idx, close)

    def _enter_layer(self, layer_idx: int, price: float) -> None:
        assert self.instrument is not None
        fractions = [self.config.notional_fraction, 0.25, 0.33, 0.50]
        frac = fractions[min(layer_idx, len(fractions) - 1)]
        equity = self._cycle_equity
        if equity is None:
            account = self.cache.account_for_venue(self.config.instrument_id.venue)
            balance = account.balance_total(self.instrument.settlement_currency) if account else None
            equity = balance.as_double() if balance else 0.0
        raw = equity * frac * self.config.leverage / (price * float(self.instrument.multiplier))
        try:
            qty = self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=qty,
            ),
        )
        self._layers_filled = max(self._layers_filled, layer_idx)

    def _manage_exit(self, high: float, close: float) -> None:
        pos = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        if not pos:
            return
        entry = float(pos[0].avg_px_open)
        stop = entry - (entry / 100.0 * self.config.stop_loss_pct)
        tp = entry + (entry / 100.0 * self.config.take_profit_pct)
        hit_stop = close <= stop
        hit_tp = close >= tp
        hit_close_line = (
            self._armed_close_line is not None
            and high >= self._armed_close_line
        )
        if hit_stop or hit_tp or hit_close_line:
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._reset_cycle()

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._opens.clear()
        self._lows.clear()
        self._highs.clear()
        self._setup_long = False
        self._open_line = None
        self._open_line_bars_left = 0
        self._setup_close = False
        self._close_line = None
        self._close_line_bars_left = 0
        self._layers_filled = 0
        self._layer_prices = []
        self._cycle_equity = None
        self._prev_close = None
        self._prev_open_line = None
        self._exit_armed = False
        self._armed_close_line = None
