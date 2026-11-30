from __future__ import annotations

from collections import deque
from datetime import timedelta
from statistics import pstdev

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class BbLagSpanCrossStopFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 1.0
    band_offset: int = 26
    warmup_days: PositiveInt = 90


class BbLagSpanCrossStopFlip(Strategy):
    """Forward-shifted Bollinger breakout with opposite-band stop entry.

    FMZ index 3569 (Trend-Breakout-Strategy-Based-on-Moving-Turning-Profile-and-
    Bollinger-Bands.md). Pine: ``crossover(hl2, upper[x_offset])`` arms long
    ``strategy.entry(..., stop=lower)``; ``crossunder(hl2, lower[x_offset])`` arms
    short stop at ``upper``; cancel when signal drops. Stop trigger uses bar
    high/low touch per Pine stop-entry semantics. Source ``period: 15m`` →
    ``15-MINUTE-LAST-EXTERNAL``. Review 2026-08-17: Bollinger ``sma``/``stdev`` use
    Pine ``source=hl2`` (not close); previous-bar armed stop is filled before this
    bar's cancel/re-arm, matching default ``process_orders_on_close=false``.
    """

    def __init__(self, config: BbLagSpanCrossStopFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        if config.band_offset < 0:
            raise ValueError("band_offset must be >= 0")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        offset = int(config.band_offset)
        length = int(config.bb_length)
        self._hl2_hist: deque[float] = deque(maxlen=offset + 3)
        self._upper_hist: deque[float] = deque(maxlen=offset + 3)
        self._lower_hist: deque[float] = deque(maxlen=offset + 3)
        self._closes: deque[float] = deque(maxlen=length)
        self._armed_side: OrderSide | None = None
        self._armed_stop: float | None = None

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
        if signals is None:
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        long_sig, short_sig, lower, upper = signals
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        # Pine places the stop on the signal bar and cancels on the next non-signal
        # bar close; fill window is this bar's high/low vs the previously armed stop.
        if (
            self._armed_stop is not None
            and self._armed_side is not None
            and not self._has_pending()
        ):
            if self._armed_side == OrderSide.BUY and high >= self._armed_stop:
                if is_short:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                if not is_long:
                    self._enter(OrderSide.BUY, close)
            elif self._armed_side == OrderSide.SELL and low <= self._armed_stop:
                if is_long:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                if not is_short:
                    self._enter(OrderSide.SELL, close)

        if long_sig:
            self._armed_side = OrderSide.BUY
            self._armed_stop = lower
        elif short_sig:
            self._armed_side = OrderSide.SELL
            self._armed_stop = upper
        else:
            self._armed_side = None
            self._armed_stop = None

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, float, float] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        hl2 = (high + low) / 2.0
        self._closes.append(hl2)
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None

        window = list(self._closes)[-length:]
        basis = sum(window) / length
        dev = float(self.config.bb_mult) * pstdev(window)
        upper = basis + dev
        lower = basis - dev
        self._hl2_hist.append(hl2)
        self._upper_hist.append(upper)
        self._lower_hist.append(lower)

        offset = int(self.config.band_offset)
        if len(self._hl2_hist) < offset + 2:
            return None

        prev_hl2 = self._hl2_hist[-2]
        curr_hl2 = self._hl2_hist[-1]
        prev_upper_off = self._upper_hist[-2 - offset]
        curr_upper_off = self._upper_hist[-1 - offset]
        prev_lower_off = self._lower_hist[-2 - offset]
        curr_lower_off = self._lower_hist[-1 - offset]

        long_sig = prev_hl2 <= prev_upper_off and curr_hl2 > curr_upper_off
        short_sig = prev_hl2 >= prev_lower_off and curr_hl2 < curr_lower_off

        if not trade:
            return None
        return long_sig, short_sig, lower, upper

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
        # 开仓统一经过当前权益、已成交和预留敞口门禁；退出路径只使用实际持仓。
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug='bb-lag-span-cross-stop-flip', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-lag-span-cross-stop-flip', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._hl2_hist.clear()
        self._upper_hist.clear()
        self._lower_hist.clear()
        self._closes.clear()
        self._armed_side = None
        self._armed_stop = None
