from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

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


class BbHaWidthFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    consecutive_candles: PositiveInt = 1
    bb_length: PositiveInt = 4
    bb_mult: PositiveFloat = 20.0
    volatility_threshold: PositiveFloat = 0.2
    warmup_days: PositiveInt = 30


class BbHaWidthFlip(Strategy):
    """Heikin-Ashi consecutive color flip gated by Bollinger band width.

    FMZ index 4481 (Bollinger-Bands-Heiken-Ashi-Short-term-Trading-Strategy.md).
    Long when N consecutive Heikin-Ashi candles are green and band width exceeds
    the volatility threshold; short on consecutive red. Opposite ``strategy.entry``
    flips. Pine ``bandWidth > volatilityThreshold`` uses absolute price units
    (default 0.2). Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL`` (narrative
    10-second bars are not a Binance kline).
    Review 2026-08-19: restored absolute ``bandWidth`` threshold (was wrongly
    ``bandWidth / close``).
    """

    def __init__(self, config: BbHaWidthFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        hist = max(int(config.bb_length), int(config.consecutive_candles)) + 5
        self._closes: deque[float] = deque(maxlen=hist)
        self._ha_pairs: deque[tuple[float, float]] = deque(maxlen=hist)
        self._ha_open: float | None = None
        self._ha_close: float | None = None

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
        if self._has_pending() or (not long_sig and not short_sig):
            return

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if long_sig:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                is_short = False
            if not is_long:
                self._enter(OrderSide.BUY, close)
                is_long = True
        if short_sig:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_short:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._closes.append(close)

        ha_close = (open_ + high + low + close) / 4.0
        if self._ha_open is None or self._ha_close is None:
            ha_open = (open_ + close) / 2.0
        else:
            ha_open = (self._ha_open + self._ha_close) / 2.0
        self._ha_open = ha_open
        self._ha_close = ha_close
        self._ha_pairs.append((ha_open, ha_close))

        length = int(self.config.bb_length)
        n_consec = int(self.config.consecutive_candles)
        if len(self._closes) < length or len(self._ha_pairs) < n_consec:
            return False, False

        window = list(self._closes)[-length:]
        basis = sum(window) / length
        stdev = sqrt(sum((x - basis) ** 2 for x in window) / length)
        band_width = 2.0 * float(self.config.bb_mult) * stdev
        wide = band_width > float(self.config.volatility_threshold)

        pairs = list(self._ha_pairs)[-n_consec:]
        green = all(hc > ho for ho, hc in pairs)
        red = all(hc < ho for ho, hc in pairs)

        long_sig = short_sig = False
        if trade:
            long_sig = green and wide
            short_sig = red and wide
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
            emit_order_sizing_rejection(strategy_slug='bb-ha-width-flip', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-ha-width-flip', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._ha_pairs.clear()
        self._ha_open = None
        self._ha_close = None
