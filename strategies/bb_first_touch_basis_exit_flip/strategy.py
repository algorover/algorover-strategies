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


class BbFirstTouchBasisExitFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 100
    bb_mult: PositiveFloat = 3.4
    warmup_days: PositiveInt = 30


class BbFirstTouchBasisExitFlip(Strategy):
    """First-touch Bollinger band entries with basis mean-reversion exits.

    FMZ index 3786 (Multi-Period-Bollinger-Bands-Touch-Trend-Reversal-Quantitative-Trading-Strategy.md).
    Executable Pine: long on first low touch of the lower band
    (``low <= lower and low[1] > lower[1]``); short on first high touch of the upper band;
    close long when ``high >= basis``, close short when ``low <= basis``. Source backtest
    ``period: 5h`` (Binance unsupported) → ``1-HOUR-LAST-EXTERNAL``; ``bb_length`` rescaled
    20×(300/60)=100 to preserve lookback window.
    """

    def __init__(self, config: BbFirstTouchBasisExitFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._prev_low: float | None = None
        self._prev_high: float | None = None
        self._prev_lower: float | None = None
        self._prev_upper: float | None = None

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
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        state = self._advance(bar, trade=True)
        if state is None:
            return

        basis = state["basis"]
        if is_long and high >= basis:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
        elif is_short and low <= basis:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_short = False

        if self._has_pending():
            return

        if state["long"] and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
        elif state["short"] and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)

    def _bands(self) -> tuple[float, float, float] | None:
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        basis = sum(window) / length
        dev = float(self.config.bb_mult) * sqrt(sum((x - basis) ** 2 for x in window) / length)
        return basis, basis + dev, basis - dev

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_low = self._prev_low
        prev_high = self._prev_high
        prev_lower = self._prev_lower
        prev_upper = self._prev_upper
        self._closes.append(close)
        bands = self._bands()
        if bands is None:
            return None
        basis, upper, lower = bands
        long_sig = False
        short_sig = False
        if prev_low is not None and prev_lower is not None and trade:
            long_sig = low <= lower and prev_low > prev_lower
        if prev_high is not None and prev_upper is not None and trade:
            short_sig = high >= upper and prev_high < prev_upper
        self._prev_low = low
        self._prev_high = high
        self._prev_lower = lower
        self._prev_upper = upper
        if not trade:
            return None
        return {"basis": basis, "long": long_sig, "short": short_sig}

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=qty,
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
            emit_order_sizing_rejection(strategy_slug='bb-first-touch-basis-exit-flip', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-first-touch-basis-exit-flip', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._prev_low = None
        self._prev_high = None
        self._prev_lower = None
        self._prev_upper = None
