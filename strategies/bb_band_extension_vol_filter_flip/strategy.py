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


class BbBandExtensionVolFilterFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    max_drawdown_pct: PositiveFloat = 5.5
    upper_breakout_pct: PositiveFloat = 0.50
    lower_breakout_pct: PositiveFloat = 0.25
    allow_long: bool = True
    allow_short: bool = False
    volatility_pct: PositiveFloat = 0.5
    long_win_pct: float = -0.15
    short_win_pct: PositiveFloat = 0.4
    warmup_days: PositiveInt = 30


class BbBandExtensionVolFilterFlip(Strategy):
    """BB band extension entries with bar-change volatility filter.

    FMZ index 4825 (Bollinger-Bands-Breakout-with-Volatility-Filter-Strategy.md).
    Flat-only entries when ``(close-open)/open <= volatility_pct``. Long when
    ``close < lower - area*lower_breakout_pct``; short when
    ``close > upper + area*upper_breakout_pct``. Take profit near opposite band;
    drawdown stop from average entry. Source ``period: 1m`` →
    ``1-MINUTE-LAST-EXTERNAL``. Default ``tradeDirection=1`` → long-only.
    """

    def __init__(self, config: BbBandExtensionVolFilterFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.bb_length)
        self._closes: deque[float] = deque(maxlen=length)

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

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long and state["long_tp"]:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
        elif is_short and state["short_tp"]:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_short = False

        if is_long and state["long_dd"]:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
        elif is_short and state["short_dd"]:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_short = False

        if self._has_pending():
            return

        if not is_long and not is_short and state["flat_entry"]:
            if state["long_entry"] and self.config.allow_long:
                self._enter(OrderSide.BUY, close)
            elif state["short_entry"] and self.config.allow_short:
                self._enter(OrderSide.SELL, close)

    def _bands(self) -> tuple[float, float, float, float] | None:
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        basis = sum(window) / length
        dev = float(self.config.bb_mult) * sqrt(sum((x - basis) ** 2 for x in window) / length)
        upper = basis + dev
        lower = basis - dev
        return basis, upper, lower, upper - lower

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        open_price = bar.open.as_double()
        self._closes.append(close)
        bands = self._bands()
        if bands is None:
            return None
        if not trade:
            return None

        _, upper, lower, area = bands
        vol_thresh = float(self.config.volatility_pct) / 100.0
        bar_change = (close - open_price) / open_price if open_price else 0.0
        high_vol = bar_change > vol_thresh

        long_entry = (
            not high_vol
            and close < lower - area * float(self.config.lower_breakout_pct)
        )
        short_entry = (
            not high_vol
            and close > upper + area * float(self.config.upper_breakout_pct)
        )
        long_tp = close > upper - area * float(self.config.long_win_pct)
        short_tp = close < lower + area * float(self.config.short_win_pct)

        long_dd = short_dd = False
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if positions:
            avg = float(positions[0].avg_px_open)
            dd_pct = float(self.config.max_drawdown_pct) / 100.0
            if self.portfolio.is_net_long(self.config.instrument_id):
                long_dd = (avg - close) / avg >= dd_pct if avg > 0 else False
            elif self.portfolio.is_net_short(self.config.instrument_id):
                short_dd = (close - avg) / avg >= dd_pct if avg > 0 else False

        return {
            "flat_entry": not high_vol,
            "long_entry": long_entry,
            "short_entry": short_entry,
            "long_tp": long_tp,
            "short_tp": short_tp,
            "long_dd": long_dd,
            "short_dd": short_dd,
        }

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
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
            emit_order_sizing_rejection(strategy_slug='bb-band-extension-vol-filter-flip', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-band-extension-vol-filter-flip', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
