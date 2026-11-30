from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from nautilus_trader.config import NonNegativeFloat, PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide, TimeInForce, TriggerType
from nautilus_trader.model.events import OrderFilled
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from strategies.tv_3commas_dca_7df4.dca_math import (
    base_order_quote,
    max_price_deviation,
    plan_safety_orders,
    safe_order_quote_size,
    stop_level_from_bo,
    stop_loss_enabled,
    take_profit_level,
    trailing_stop_from_extremum,
)
from strategies.tv_3commas_dca_7df4.deal_start import DealStartEngine

STRATEGY_SLUG = "tv-3commas-dca-7df4"

SUPPORTED_DEAL_START = frozenset({"Start ASAP", "RSI-7", "TV presets"})
SUPPORTED_DIRECTIONS = frozenset({"Long", "Short"})
SUPPORTED_TP_TYPES = frozenset({"% from total volume", "% from base order"})
SUPPORTED_SIZE_TYPES = frozenset({"Fixed", "% of equity"})


class Tv3commasDca7df4Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "15-MINUTE-LAST-EXTERNAL"
    dsc_indicator_bar_spec: str = ""
    take_profit_pct: NonNegativeFloat = 4.5
    take_profit_type: str = "% from total volume"
    trailing_take_profit_pct: NonNegativeFloat = 0.0
    stop_loss_pct: NonNegativeFloat = 0.0
    order_size_type: str = "Fixed"
    base_order_quote: PositiveFloat = 100.0
    safety_order_quote: PositiveFloat = 140.0
    max_safety_orders: PositiveInt = 6
    price_deviation_pct: NonNegativeFloat = 1.5
    safety_order_volume_scale: PositiveFloat = 1.5
    safety_order_step_scale: PositiveFloat = 1.6
    deal_start_mode: str = "RSI-7"
    dsc_rsi_threshold: PositiveFloat = 30.0
    dsc_technical_strength: str = "Strong"
    bot_direction: str = "Long"
    warmup_days: PositiveInt = 30
    backtest_start_ns: int = 0
    backtest_end_ns: int = 0


class Tv3commasDca7df4(Strategy):
    """DCA limit grid with deal-start filters and take-profit or trailing take-profit exits.

    Pine ``security(syminfo.tickerid, dsc_res, ...)`` maps to an optional ``dsc_indicator_bar_spec``
    subscription; an empty spec inlines deal-start logic on the chart bars. Base and safety entries
    are good-till-cancelled limits; exits are reduce-only limit or stop orders keyed to position size.
    """

    def __init__(self, config: Tv3commasDca7df4Config) -> None:
        super().__init__(config)
        if config.deal_start_mode not in SUPPORTED_DEAL_START:
            raise ValueError(f"Unsupported deal_start_mode: {config.deal_start_mode}")
        if config.bot_direction not in SUPPORTED_DIRECTIONS:
            raise ValueError(f"Unsupported bot_direction: {config.bot_direction}")
        if config.take_profit_type not in SUPPORTED_TP_TYPES:
            raise ValueError(f"Unsupported take_profit_type: {config.take_profit_type}")
        if config.order_size_type not in SUPPORTED_SIZE_TYPES:
            raise ValueError(f"Unsupported order_size_type: {config.order_size_type}")

        self.instrument: Instrument | None = None
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta != requested.spec.timedelta:
            raise ValueError("bar_type must match signal_bar_spec interval")
        self.signal_bar_type = config.bar_type
        self.is_long = config.bot_direction == "Long"
        self.take_profit = float(config.take_profit_pct) / 100.0
        self.stop_loss = float(config.stop_loss_pct) / 100.0
        self.ttp = float(config.trailing_take_profit_pct) / 100.0
        self.price_deviation = float(config.price_deviation_pct) / 100.0
        self.max_dev = max_price_deviation(
            self.price_deviation,
            float(config.safety_order_step_scale),
            int(config.max_safety_orders),
        )

        self._chart_engine = DealStartEngine(
            mode=config.deal_start_mode,
            is_long=self.is_long,
            rsi_threshold=float(config.dsc_rsi_threshold),
            technical_strength=config.dsc_technical_strength,
        )
        self._indicator_engine: DealStartEngine | None = None
        self._indicator_bar_type: BarType | None = None
        self._use_mtf = bool(config.dsc_indicator_bar_spec.strip())
        if self._use_mtf:
            self._indicator_bar_type = BarType.from_str(
                f"{config.instrument_id}-{config.dsc_indicator_bar_spec.strip()}",
            )
            if self._indicator_bar_type.spec.timedelta < self.signal_bar_type.spec.timedelta:
                raise ValueError("indicator bar must not be lower than chart bar")
            self._indicator_engine = DealStartEngine(
                mode=config.deal_start_mode,
                is_long=self.is_long,
                rsi_threshold=float(config.dsc_rsi_threshold),
                technical_strength=config.dsc_technical_strength,
            )

        self._dsc_condition = False
        self._bo_level = 0.0
        self._cycle_bo_level = 0.0
        self._cycle_active = False
        self._entry_order_ids: set[str] = set()
        self._exit_order = None
        self._exit_signature: tuple[str, float, float] | None = None
        self._ttp_active = False
        self._ttp_extremum = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        if self._use_mtf and self._indicator_bar_type is not None:
            self.request_bars(self._indicator_bar_type, start=start)
            self.subscribe_bars(self._indicator_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self._indicator_bar_type:
            self._update_indicator_bar(data)
        elif data.bar_type == self.signal_bar_type and not self._use_mtf:
            self._update_chart_deal_start(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self._indicator_bar_type:
            self._update_indicator_bar(bar)
            return
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        if not self._use_mtf:
            self._update_chart_deal_start(bar)
        self._on_signal_bar(bar)

    def _update_indicator_bar(self, bar: Bar) -> None:
        assert self._indicator_engine is not None
        o, h, l, c, v = self._ohlcv(bar)
        self._indicator_engine.update_bar(o, h, l, c, v)
        self._dsc_condition, self._bo_level = self._indicator_engine.snapshot()

    def _update_chart_deal_start(self, bar: Bar) -> None:
        o, h, l, c, v = self._ohlcv(bar)
        self._chart_engine.update_bar(o, h, l, c, v)
        self._dsc_condition, self._bo_level = self._chart_engine.snapshot()

    def _on_signal_bar(self, bar: Bar) -> None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        if close <= 0.0:
            return
        if not self._within_window(bar.ts_event):
            return

        position = self._open_position()
        if position is None:
            self._ttp_active = False
            self._ttp_extremum = 0.0
            if self._cycle_active and not self._has_open_entry_orders():
                self._reset_cycle()
            if not self._cycle_active and close > 0.0 and self._account_equity() > 0.0:
                if self._dsc_condition and self._bo_level > 0.0:
                    self._open_deal(self._bo_level)
            return

        avg = float(position.avg_px_open)
        qty = position.quantity
        self._manage_exits(
            bo_level=self._cycle_bo_level,
            position_avg=avg,
            quantity=qty,
            high=high,
            low=low,
        )

    def _open_deal(self, bo_level: float) -> None:
        assert self.instrument is not None
        equity = self._account_equity()
        base_quote = base_order_quote(
            float(self.config.base_order_quote),
            self.config.order_size_type,
            equity,
        )
        safe_quote = safe_order_quote_size(
            float(self.config.safety_order_quote),
            self.config.order_size_type,
            equity,
        )
        entry_side = OrderSide.BUY if self.is_long else OrderSide.SELL
        self._submit_entry_limit(entry_side, bo_level, base_quote)
        self._cycle_bo_level = bo_level
        self._cycle_active = True
        for plan in plan_safety_orders(
            bo_level=bo_level,
            safe_order=safe_quote,
            price_deviation=self.price_deviation,
            volume_scale=float(self.config.safety_order_volume_scale),
            step_scale=float(self.config.safety_order_step_scale),
            max_safe_order=int(self.config.max_safety_orders),
            is_long=self.is_long,
        ):
            last = plan.price
            self._submit_entry_limit(entry_side, plan.price, plan.quote_notional)

    def _manage_exits(
        self,
        *,
        bo_level: float,
        position_avg: float,
        quantity,
        high: float,
        low: float,
    ) -> None:
        tp_level = take_profit_level(
            take_profit=self.take_profit,
            take_profit_type=self.config.take_profit_type,
            position_avg=position_avg,
            bo_level=bo_level,
            is_long=self.is_long,
        )
        sl_level = stop_level_from_bo(bo_level, self.stop_loss, self.is_long)
        exit_side = OrderSide.SELL if self.is_long else OrderSide.BUY

        if stop_loss_enabled(self.stop_loss, self.max_dev) and not self._ttp_active:
            hit = low < sl_level if self.is_long else high > sl_level
            if hit:
                self._replace_exit("stop", sl_level, quantity, exit_side)
                return

        if self.ttp <= 0.0:
            self._replace_exit("limit", tp_level, quantity, exit_side)
            return

        activated = high >= tp_level if self.is_long else low <= tp_level
        if activated:
            self._ttp_extremum = max(high, self._ttp_extremum) if self.is_long else min(
                low, self._ttp_extremum or low,
            )
            self._ttp_active = True
        if self._ttp_active:
            ttp_level = trailing_stop_from_extremum(self._ttp_extremum, self.ttp, self.is_long)
            self._replace_exit("stop", ttp_level, quantity, exit_side)

    def _replace_exit(self, kind: str, price: float, quantity, side: OrderSide) -> None:
        assert self.instrument is not None
        rounded = self.instrument.make_price(price)
        signature = (kind, rounded.as_double(), quantity.as_double())
        if signature == self._exit_signature:
            return
        if self._exit_order is not None:
            self.cancel_order(self._exit_order)
        if kind == "limit":
            order = self.order_factory.limit(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                price=rounded,
                time_in_force=TimeInForce.GTC,
                reduce_only=True,
            )
        else:
            order = self.order_factory.stop_market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                trigger_price=rounded,
                trigger_type=TriggerType.LAST_PRICE,
                time_in_force=TimeInForce.GTC,
                reduce_only=True,
            )
        self._exit_order = order
        self._exit_signature = signature
        self.submit_order(order)

    def _submit_entry_limit(self, side: OrderSide, price: float, quote: float) -> None:
        assert self.instrument is not None
        multiplier = float(self.instrument.multiplier)
        raw_qty = quote / (price * multiplier)
        try:
            quantity = self.instrument.make_qty(raw_qty, round_down=True)
        except ValueError:
            self.log.warning(f"Entry quantity below minimum at price {price}")
            return
        order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            price=self.instrument.make_price(price),
            time_in_force=TimeInForce.GTC,
        )
        self._entry_order_ids.add(str(order.client_order_id))
        self.submit_order(order)

    def on_order_filled(self, event: OrderFilled) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        order_id = str(event.client_order_id)
        if self._exit_order is not None and order_id == str(self._exit_order.client_order_id):
            if self._open_position() is None:
                self.cancel_all_orders(self.config.instrument_id)
                self._reset_cycle()

    def on_order_canceled(self, event) -> None:
        self._entry_order_ids.discard(str(event.client_order_id))
        if self._exit_order is not None and str(event.client_order_id) == str(self._exit_order.client_order_id):
            self._exit_order = None
            self._exit_signature = None

    def _within_window(self, ts_event: int) -> bool:
        start_ns = int(self.config.backtest_start_ns)
        end_ns = int(self.config.backtest_end_ns)
        if start_ns <= 0 and end_ns <= 0:
            return True
        if start_ns > 0 and ts_event < start_ns:
            return False
        return not (end_ns > 0 and ts_event > end_ns)

    def _account_equity(self) -> float:
        account = self.portfolio.account(self.config.instrument_id.venue)
        if account is None:
            return 0.0
        return float(account.balance_total().as_double())

    def _open_position(self):
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return positions[0] if positions else None

    def _has_open_entry_orders(self) -> bool:
        open_ids = {
            str(order.client_order_id)
            for order in self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        }
        return bool(self._entry_order_ids & open_ids)

    def _reset_cycle(self) -> None:
        self._cycle_active = False
        self._cycle_bo_level = 0.0
        self._entry_order_ids.clear()
        self._exit_order = None
        self._exit_signature = None
        self._ttp_active = False
        self._ttp_extremum = 0.0

    @staticmethod
    def _ohlcv(bar: Bar) -> tuple[float, float, float, float, float]:
        return (
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
            bar.volume.as_double(),
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        if self._indicator_bar_type is not None:
            self.unsubscribe_bars(self._indicator_bar_type)
        self._reset_cycle()

    def on_reset(self) -> None:
        self._chart_engine.reset()
        if self._indicator_engine is not None:
            self._indicator_engine.reset()
        self._reset_cycle()
        self._dsc_condition = False
        self._bo_level = 0.0
