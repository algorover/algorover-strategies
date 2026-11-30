from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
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
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class BtcMtfEmaMaLongBracketConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf_bar_spec: str = "4-HOUR-LAST-EXTERNAL"
    ma50_length: PositiveInt = 50
    ma200_length: PositiveInt = 200
    ema_length: PositiveInt = 22
    ema_sma_gap_pct: PositiveFloat = 1.0
    stop_loss_open_pct: PositiveFloat = 5.0
    take_profit_close_pct: PositiveFloat = 30.0
    dip_close_pct: PositiveFloat = 0.1
    warmup_days: PositiveInt = 250


class BtcMtfEmaMaLongBracket(Strategy):
    """Daily chart long-only MTF EMA/SMA50/SMA200 filter with percent brackets.

    FMZ index 3567 (基于移动平均线金叉死叉的交易策略BTC-Trading-Strategy-Based-on-Moving-Average-Crossover.md).
    Pine ``request.security`` feeds SMA50/EMA on 4h and SMA200 on daily. Chart-TF ``emaClose``
    (daily EMA(22)) drives ``up``/``down`` and ``emaClose < sma50``; 4h ``ema`` is used for
    ``ema > sma50`` and the 1% premium. ``strategy.exit`` from open/close percents plus dip close.
    Primary bar TF: source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``; HTF ``4-HOUR`` catalog required.
    ``securityNoRepaint`` approximated by completed HTF bar values.
    2026-08-17: Review used chart-TF emaClose vs HTF ema; skipped same-bar re-entry after close.
    """

    def __init__(self, config: BtcMtfEmaMaLongBracketConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.htf_bar_type = BarType.from_str(f"{config.instrument_id}-{config.htf_bar_spec}")
        self._htf_sma50 = SimpleMovingAverage(int(config.ma50_length))
        self._htf_ema = ExponentialMovingAverage(int(config.ema_length))
        self._ltf_sma200 = SimpleMovingAverage(int(config.ma200_length))
        self._ltf_ema = ExponentialMovingAverage(int(config.ema_length))
        self._prev_daily_htf_ema: float | None = None
        self._prev_close: float | None = None
        self._htf_sma50_val = 0.0
        self._htf_ema_val = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.htf_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.htf_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.htf_bar_type:
            self._advance_htf(data.close.as_double())
        elif data.bar_type == self.signal_bar_type:
            self._advance_ltf(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.htf_bar_type:
            self._advance_htf(bar.close.as_double())
            return
        if bar.bar_type != self.signal_bar_type:
            return

        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        was_long = self.portfolio.is_net_long(self.config.instrument_id)
        start_long, close_when = self._advance_ltf(bar, trade=True)

        if was_long:
            self._refresh_brackets(open_px, close)
            if self._bracket_hit(high=high, low=low) or close_when:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()

        # Pine: entry then exit/close. Same-bar flatten does not re-open.
        if start_long and (not was_long) and (not close_when) and (not self._has_pending()):
            self._enter(OrderSide.BUY, close)
            self._arm_brackets(open_px, close)

        if self._htf_ema.initialized:
            self._prev_daily_htf_ema = self._htf_ema_val
        self._prev_close = close

    def _advance_htf(self, close: float) -> None:
        self._htf_sma50.update_raw(close)
        self._htf_ema.update_raw(close)
        if self._htf_sma50.initialized:
            self._htf_sma50_val = float(self._htf_sma50.value)
        if self._htf_ema.initialized:
            self._htf_ema_val = float(self._htf_ema.value)

    def _advance_ltf(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        low = bar.low.as_double()
        self._ltf_sma200.update_raw(close)
        self._ltf_ema.update_raw(close)
        if not trade:
            if self._htf_ema.initialized:
                self._prev_daily_htf_ema = self._htf_ema_val
            self._prev_close = close
            return False, False
        if (
            not self._ltf_sma200.initialized
            or not self._ltf_ema.initialized
            or self._prev_daily_htf_ema is None
            or not self._htf_ema.initialized
        ):
            return False, False

        daily_ema = float(self._ltf_ema.value)
        sma200 = float(self._ltf_sma200.value)
        ema = self._htf_ema_val
        sma50 = self._htf_sma50_val
        prev_htf = self._prev_daily_htf_ema
        up = daily_ema > prev_htf
        down = daily_ema < prev_htf
        gap_ok = (
            (100.0 - (sma50 / ema * 100.0)) > float(self.config.ema_sma_gap_pct) if ema > 0 else False
        )
        start_long = up and ema > sma50 and sma50 > sma200 and gap_ok
        prev_close = self._prev_close if self._prev_close is not None else close
        dip = (low / prev_close * 100.0 - 100.0) < -float(self.config.dip_close_pct)
        close_when = (down and dip) or daily_ema < sma50
        return start_long, close_when

    def _arm_brackets(self, open_px: float, close: float) -> None:
        sl_dist = open_px * float(self.config.stop_loss_open_pct) / 100.0
        tp_dist = close * float(self.config.take_profit_close_pct) / 100.0
        self._stop_price = open_px - sl_dist
        self._take_profit_price = close + tp_dist

    def _refresh_brackets(self, open_px: float, close: float) -> None:
        self._arm_brackets(open_px, close)

    def _bracket_hit(self, *, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        return low <= self._stop_price or high >= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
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
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="btc-mtf-ema-ma-long-bracket",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="btc-mtf-ema-ma-long-bracket",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.htf_bar_type)

    def on_reset(self) -> None:
        self._htf_sma50.reset()
        self._htf_ema.reset()
        self._ltf_sma200.reset()
        self._ltf_ema.reset()
        self._prev_daily_htf_ema = None
        self._prev_close = None
        self._htf_sma50_val = 0.0
        self._htf_ema_val = 0.0
        self._clear_brackets()
