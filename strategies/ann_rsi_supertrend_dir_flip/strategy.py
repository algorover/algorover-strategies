from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot

from strategies.ann_rsi_supertrend_dir_flip._ann_rsi_weights import (
    _AnnFeatureEngine,
    _PineRsi,
    tangentdiff,
)


class _AnnRsiDirTracker:
    """ANN-seeded RSI band direction tracker from FMZ 4983 Pine."""

    def __init__(self, rsi_period: int, rsi_multiplier: float, use_wicks: bool) -> None:
        self._seed_rsi = _PineRsi(rsi_period)
        self._rsi_multiplier = rsi_multiplier
        self._use_wicks = use_wicks
        self._ann = _AnnFeatureEngine()
        self.long_stop: float | None = None
        self.short_stop: float | None = None
        self.direction = 1
        self._prev_close: float | None = None
        self._prev_high: float | None = None
        self._prev_low: float | None = None

    def update(
        self,
        high: float,
        low: float,
        close: float,
        volume: float,
    ) -> tuple[bool, bool] | None:
        ann_out = self._ann.update(close, volume)
        if ann_out is None:
            return None

        chg_src = tangentdiff(close, self._prev_close) * 100.0 if self._prev_close is not None else 0.0
        seed = ann_out - chg_src
        srsi = self._rsi_multiplier * self._seed_rsi.update(seed)
        hl2 = (high + low) / 2.0
        raw_long = hl2 - srsi
        raw_short = hl2 + srsi

        if self.long_stop is None or self.short_stop is None:
            long_prev, short_prev, prior_dir = raw_long, raw_short, self.direction
            self.long_stop, self.short_stop = raw_long, raw_short
        else:
            long_prev, short_prev, prior_dir = self.long_stop, self.short_stop, self.direction
            prev_ref = self._prev_low if self._use_wicks else self._prev_close
            prev_ref_high = self._prev_high if self._use_wicks else self._prev_close
            if prev_ref is not None and prev_ref > long_prev:
                self.long_stop = max(raw_long, long_prev)
            else:
                self.long_stop = raw_long
            if prev_ref_high is not None and prev_ref_high < short_prev:
                self.short_stop = min(raw_short, short_prev)
            else:
                self.short_stop = raw_short

        check_high = high if self._use_wicks else close
        check_low = low if self._use_wicks else close
        if prior_dir == -1 and check_high > short_prev:
            self.direction = 1
        elif prior_dir == 1 and check_low < long_prev:
            self.direction = -1

        self._prev_close = close
        self._prev_high = high
        self._prev_low = low
        long_flip = prior_dir == -1 and self.direction == 1
        short_flip = prior_dir == 1 and self.direction == -1
        return long_flip, short_flip

    def reset(self) -> None:
        period = self._seed_rsi.length
        mult = self._rsi_multiplier
        wicks = self._use_wicks
        self._ann = _AnnFeatureEngine()
        self._seed_rsi = _PineRsi(period)
        self._rsi_multiplier = mult
        self._use_wicks = wicks
        self.long_stop = self.short_stop = None
        self.direction = 1
        self._prev_close = None
        self._prev_high = None
        self._prev_low = None


class AnnRsiSupertrendDirFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 21
    rsi_multiplier: PositiveFloat = 4.0
    use_wicks: bool = False
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 60


class AnnRsiSupertrendDirFlip(Strategy):
    """Fixed-weight ANN with RSI-seeded dynamic stops and direction flips.

    FMZ index 4983 (神经网络超级趋势策略Neural-Network-Super-Trend-Strategy.md). Pine feeds
    tangent-diff features through a hard-coded tanh network (BB mid = SMA20, stdev avg = EMA20
    per Pine), subtracts scaled close change to seed RSI bands around hl2, then enters long/short
    on ``dir`` flips. Source ``period: 2h``
    → ``2-HOUR-LAST-EXTERNAL`` (Binance supports 2h; not remapped).
    """

    def __init__(self, config: AnnRsiSupertrendDirFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._tracker = _AnnRsiDirTracker(
            int(config.rsi_period),
            float(config.rsi_multiplier),
            bool(config.use_wicks),
        )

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
        if signals is None or self._has_pending():
            return

        long_flip, short_flip = signals
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if long_flip:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_long:
                self._enter(OrderSide.BUY, close)
        elif short_flip:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_short:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        volume = bar.volume.as_double()
        flips = self._tracker.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
            volume,
        )
        if not trade:
            return None
        return flips

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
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
            emit_order_sizing_rejection(strategy_slug="ann_rsi_supertrend_dir_flip", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="ann_rsi_supertrend_dir_flip", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._tracker.reset()
