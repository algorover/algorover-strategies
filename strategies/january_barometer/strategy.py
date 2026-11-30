from __future__ import annotations

from datetime import datetime
from datetime import timedelta
from zoneinfo import ZoneInfo

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


NEW_YORK = ZoneInfo("America/New_York")


def january_target(month: int, previous_month: int | None, january_return: float | None) -> str | None:
    """返回月份切换时的目标；非切换日不产生新目标。"""
    if previous_month is None or month == previous_month:
        return None
    if month == 1:
        return "EQUITY"
    if previous_month == 1 and month == 2 and january_return is not None:
        return "EQUITY" if january_return > 0.0 else "DEFENSIVE"
    return None


STRATEGY_SLUG = "january-barometer"

def _validate_managed_bounds(config, *, max_order_fraction: float = 1.0) -> None:
    """Reject a preset that cannot fit one order inside the equity cap."""
    if float(config.order_fraction) > max_order_fraction:
        raise ValueError("order_fraction exceeds the strategy envelope")
    if float(config.stop_loss_pct) >= 1.0:
        raise ValueError("stop_loss_pct must be < 1")
    equivalent = config.max_equivalent_leverage if config.max_equivalent_leverage is not None else config.leverage
    if float(config.order_fraction) * float(config.leverage) > float(equivalent) + 1e-9:
        raise ValueError("order_fraction exceeds the equivalent leverage cap")


def protective_stop_hit(*, side: str, entry: float, price: float, stop_loss_pct: float) -> bool:
    """True when price has moved against the average entry by the configured fraction."""
    if entry <= 0.0 or price <= 0.0 or stop_loss_pct <= 0.0 or stop_loss_pct >= 1.0:
        return False
    if side == "LONG":
        return price <= entry * (1.0 - stop_loss_pct)
    if side == "SHORT":
        return price >= entry * (1.0 + stop_loss_pct)
    return False

class JanuaryBarometerConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """一月晴雨表 SPY/BIL 轮动配置。"""

    equity_instrument_id: InstrumentId
    equity_bar_type: BarType
    defensive_instrument_id: InstrumentId
    defensive_bar_type: BarType
    initial_capital: PositiveFloat = 100_000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 0.05
    warmup_days: PositiveInt = 5
    evaluation_start_ns: int = 0


class JanuaryBarometer(Strategy):
    """一月持有 SPY；若一月收益为负，则二月至年底持有 BIL。"""

    def __init__(self, config: JanuaryBarometerConfig) -> None:
        super().__init__(config)
        if config.equity_instrument_id == config.defensive_instrument_id:
            raise ValueError("equity and defensive instruments must differ")
        if config.equity_bar_type.instrument_id != config.equity_instrument_id:
            raise ValueError("equity_bar_type must belong to equity_instrument_id")
        if config.defensive_bar_type.instrument_id != config.defensive_instrument_id:
            raise ValueError("defensive_bar_type must belong to defensive_instrument_id")
        _validate_managed_bounds(config)

        self._instruments: dict[InstrumentId, Instrument] = {}
        self._daily_prices: dict[int, dict[InstrumentId, float]] = {}
        self._latest_prices: dict[InstrumentId, float] = {}
        self._previous_month: int | None = None
        self._january_start: float | None = None
        self._pending_target: InstrumentId | None = None
        self._pending_target_id: str | None = None

    def on_start(self) -> None:
        self._restore_pending_target()
        for instrument_id in self._instrument_ids():
            instrument = self.cache.instrument(instrument_id)
            if instrument is None:
                self.log.error(f"Instrument unavailable: {instrument_id}")
                self.stop()
                return
            self._instruments[instrument_id] = instrument

        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        for bar_type in self._bar_types():
            self.request_bars(bar_type, start=start)
            self.subscribe_bars(bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type in self._bar_types():
            self._latest_prices[data.bar_type.instrument_id] = data.close.as_double()

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type not in self._bar_types():
            return
        self._latest_prices[bar.bar_type.instrument_id] = bar.close.as_double()
        same_day = self._daily_prices.setdefault(bar.ts_event, {})
        same_day[bar.bar_type.instrument_id] = bar.close.as_double()
        if any(instrument_id not in same_day for instrument_id in self._instrument_ids()):
            return

        equity_price = same_day[self.config.equity_instrument_id]
        month = datetime.fromtimestamp(bar.ts_event / 1e9, tz=NEW_YORK).month
        january_return = None
        if self._previous_month == 1 and self._january_start:
            january_return = equity_price / self._january_start - 1.0
        target = january_target(month, self._previous_month, january_return)
        if month == 1 and self._previous_month != 1:
            self._january_start = equity_price
        self._previous_month = month
        self._daily_prices.pop(bar.ts_event, None)

        # 预热 bars 只建立月份状态，评估起点之前不发送订单。
        if bar.ts_event < int(self.config.evaluation_start_ns) or target is None or self._has_active_orders():
            return
        for instrument_id, price in same_day.items():
            if self._exit_if_stopped(instrument_id, price):
                return
        target_id = (
            self.config.equity_instrument_id
            if target == "EQUITY"
            else self.config.defensive_instrument_id
        )
        self._rotate_to(target_id)

    def _rotate_to(self, target_id: InstrumentId) -> None:
        other_id = (
            self.config.defensive_instrument_id
            if target_id == self.config.equity_instrument_id
            else self.config.equity_instrument_id
        )
        if self.portfolio.is_net_long(target_id) and not self.portfolio.is_net_long(other_id):
            return
        if self.portfolio.is_net_long(other_id) or self.portfolio.is_net_short(other_id):
            self._set_pending_target(target_id)
            self.close_all_positions(other_id, reduce_only=True)
            return
        if self.portfolio.is_net_short(target_id):
            self._set_pending_target(target_id)
            self.close_all_positions(target_id, reduce_only=True)
            return
        self._enter(target_id)

    def _set_pending_target(self, target_id: InstrumentId | None) -> None:
        self._pending_target = target_id
        self._pending_target_id = None if target_id is None else str(target_id)

    def _restore_pending_target(self) -> None:
        """自动恢复只能保存字符串；重启后把待建仓目标还原成 InstrumentId。"""
        if self._pending_target is None and self._pending_target_id:
            self._pending_target = InstrumentId.from_str(self._pending_target_id)

    def on_position_closed(self, event) -> None:
        """两条配置腿都平完、且没有活动订单后，再建立目标仓。"""
        self._restore_pending_target()
        if self._pending_target is None or self._has_active_orders():
            return
        if any(
            self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id)
            for instrument_id in self._instrument_ids()
        ):
            return
        target_id = self._pending_target
        self._set_pending_target(None)
        self._enter(target_id)

    def _enter(self, instrument_id: InstrumentId) -> None:
        instrument = self._instruments.get(instrument_id)
        price = self._latest_prices.get(instrument_id)
        if instrument is None or price is None or price <= 0.0:
            return
        quantity = self._sized_quantity(instrument, price)
        if quantity is None or float(quantity) <= 0.0:
            return
        self.submit_order(self.order_factory.market(
            instrument_id=instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        ))

    def _has_active_orders(self) -> bool:
        return any(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
            for instrument_id in self._instrument_ids()
        )

    def _instrument_ids(self) -> tuple[InstrumentId, InstrumentId]:
        return self.config.equity_instrument_id, self.config.defensive_instrument_id

    def _bar_types(self) -> tuple[BarType, BarType]:
        return self.config.equity_bar_type, self.config.defensive_bar_type


    def _exposure_ids(self) -> list:
        if hasattr(self.config, "instrument_ids"):
            return list(self.config.instrument_ids)
        return [self.config.instrument_id]

    def _sized_quantity(self, instrument, price: float, *, size_multiplier: float = 1.0, reserved_extra: float = 0.0):
        """Size one opening from the Runtime snapshot. Exits do not call this."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio,
                self.cache,
                self._exposure_ids(),
                fallback_price=price,
            )
            multiplier = float(instrument.multiplier)
            reserved = snapshot.reserved_open_order_exposure + reserved_extra
            decision = capital_fraction_decision(
                initial_capital=self.config.initial_capital,
                leverage=self.config.leverage,
                order_fraction=self.config.order_fraction,
                max_total_exposure_fraction=self.config.max_total_exposure_fraction,
                max_equivalent_leverage=self.config.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=reserved,
                price=price,
                contract_multiplier=multiplier,
                strategy_size_multiplier=size_multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
            )
            validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(instrument.min_quantity) if instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(instrument.min_notional) if instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(instrument.id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(instrument.id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": reserved,
                "maximum_notional": decision.maximum_notional,
            },
        )
        return quantity

    def _exit_if_stopped(self, instrument_id, price: float) -> bool:
        """Close the actual position reduce-only after the protective stop."""
        positions = list(self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id))
        hit = False
        for position in positions:
            if position.is_long:
                side = "LONG"
            elif position.is_short:
                side = "SHORT"
            else:
                continue
            if protective_stop_hit(
                side=side,
                entry=float(position.avg_px_open),
                price=price,
                stop_loss_pct=float(self.config.stop_loss_pct),
            ):
                hit = True
                break
        if not hit:
            return False
        self.cancel_all_orders(instrument_id)
        self.close_all_positions(instrument_id, reduce_only=True)
        return True

    def on_stop(self) -> None:
        self._set_pending_target(None)
        for instrument_id in self._instrument_ids():
            self.cancel_all_orders(instrument_id)
            self.close_all_positions(instrument_id, reduce_only=True)
        for bar_type in self._bar_types():
            self.unsubscribe_bars(bar_type)

    def on_reset(self) -> None:
        self._daily_prices.clear()
        self._latest_prices.clear()
        self._previous_month = None
        self._january_start = None
        self._set_pending_target(None)
