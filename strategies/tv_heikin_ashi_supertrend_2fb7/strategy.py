from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from strategies.tv_heikin_ashi_supertrend_2fb7.signal_engine import HaSupertrendSignal

STRATEGY_SLUG = "tv-heikin-ashi-supertrend-2fb7"


class TvHeikinAshiSupertrend2fb7Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    supertrend_atr_period: PositiveInt = 10
    supertrend_atr_multiplier: PositiveFloat = 2.7
    profit_target_percent: PositiveFloat = 47.0
    stop_limit_trigger_percent: PositiveFloat = 21.0
    stop_limit_offset_percent: PositiveFloat = 0.10
    enable_move_stop: bool = True
    move_stop_to_percent: PositiveFloat = 1.0
    move_stop_after_percent: PositiveFloat = 4.0
    min_bars_before_stop: PositiveInt = 2
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class TvHeikinAshiSupertrend2fb7(Strategy):
    """Heikin-Ashi SuperTrend flips with staged percent profit and stop exits.

    Same-timeframe Heikin ``request.security`` feeds are inlined. Stop-limit stages
    follow the source trigger/limit offset; move-stop arms after the configured
    profit threshold and re-anchors the limit stop.
    """

    def __init__(self, config: TvHeikinAshiSupertrend2fb7Config) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.signal = HaSupertrendSignal(
            atr_period=int(config.supertrend_atr_period),
            atr_multiplier=float(config.supertrend_atr_multiplier),
        )
        self._bars_in_trade = 0
        self._move_stop_triggered = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.signal_bar_type and self.instrument is not None:
            self._process_bar(bar, allow_orders=True)

    def _avg_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_prices(self, entry: float, *, is_long: bool) -> tuple[float, float]:
        c = self.config
        if is_long:
            limit = entry * (1.0 - c.stop_limit_trigger_percent / 100.0)
            if self._move_stop_triggered and c.enable_move_stop:
                limit = entry * (1.0 + c.move_stop_to_percent / 100.0)
            trigger = limit * (1.0 + c.stop_limit_offset_percent / 100.0)
            return trigger, limit
        limit = entry * (1.0 + c.stop_limit_trigger_percent / 100.0)
        if self._move_stop_triggered and c.enable_move_stop:
            limit = entry * (1.0 - c.move_stop_to_percent / 100.0)
        trigger = limit * (1.0 - c.stop_limit_offset_percent / 100.0)
        return trigger, limit

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        o, h, l, c = (
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        signal_bar = self.signal.update(o, h, l, c)

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        if not in_position:
            self._bars_in_trade = 0
            self._move_stop_triggered = False
        elif allow_orders:
            self._bars_in_trade += 1

        if not allow_orders:
            return

        self._deferred_entry = None
        entry = self._avg_entry()

        if in_position and entry is not None:
            c_cfg = self.config
            if c_cfg.enable_move_stop and not self._move_stop_triggered:
                after = entry * (1.0 + c_cfg.move_stop_after_percent / 100.0) if is_long else entry * (
                    1.0 - c_cfg.move_stop_after_percent / 100.0
                )
                if is_long and h > after:
                    self._move_stop_triggered = True
                elif is_short and l < after:
                    self._move_stop_triggered = True

        exit_signal = False
        if in_position and entry is not None:
            profit_target = (
                entry * (1.0 + self.config.profit_target_percent / 100.0)
                if is_long
                else entry * (1.0 - self.config.profit_target_percent / 100.0)
            )
            if is_long and c > profit_target:
                exit_signal = True
            elif is_short and c < profit_target:
                exit_signal = True

            if not exit_signal and self._bars_in_trade > int(self.config.min_bars_before_stop):
                trigger, _ = self._stop_prices(entry, is_long=is_long)
                if is_long and c < trigger:
                    exit_signal = True
                elif is_short and c > trigger:
                    exit_signal = True

        if self._exit_pending or exit_signal:
            if self._latch_exit(in_position):
                return

        if signal_bar is None or self._has_pending_orders():
            return

        if signal_bar.open_long:
            self._set_position("LONG", c)
        elif signal_bar.open_short:
            self._set_position("SHORT", c)

    def _set_position(self, target: str, price: float) -> None:
        assert self.instrument is not None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if target == "LONG" and is_long:
            return
        if target == "SHORT" and is_short:
            return
        side = OrderSide.BUY if target == "LONG" else OrderSide.SELL
        reversing = (target == "LONG" and is_short) or (target == "SHORT" and is_long)
        if reversing:
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if not is_long and not is_short:
            self._submit_entry(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._submit_entry(side, price)

    def _latch_exit(self, in_position: bool) -> bool:
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _submit_entry(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _qty(self, price: float):
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity) if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional) if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": float(quantity),
            },
        )
        return quantity

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        c = self.config
        self.signal = HaSupertrendSignal(
            atr_period=int(c.supertrend_atr_period),
            atr_multiplier=float(c.supertrend_atr_multiplier),
        )
        self._bars_in_trade = 0
        self._move_stop_triggered = False
        self._deferred_entry = None
        self._exit_pending = False
