from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from datetime import timedelta
from datetime import timezone

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class BtstDecision:
    """Return the source entry and exit decisions for one completed bar."""

    buy: bool
    sell: bool
    bullish_engulfing: bool
    morning_star: bool
    three_white_soldiers: bool
    selected: bool
    overextended: bool


class BtstSignalModel:
    """Evaluate the Pine expressions in source-bar order without repairing them."""

    def __init__(
        self,
        selection_hour: int = 15,
        selection_min_pct: float = 2.0,
        selection_max_pct: float = 3.0,
        overextended_max_pct: float = 5.0,
        overextended_min_pct: float = -10.0,
    ) -> None:
        if not 0 <= selection_hour <= 23:
            raise ValueError("selection_hour must be between 0 and 23")
        if selection_min_pct > selection_max_pct:
            raise ValueError("selection percentage range is invalid")
        if overextended_min_pct > overextended_max_pct:
            raise ValueError("overextension percentage range is invalid")
        self.selection_hour = selection_hour
        self.selection_min_pct = selection_min_pct
        self.selection_max_pct = selection_max_pct
        self.overextended_max_pct = overextended_max_pct
        self.overextended_min_pct = overextended_min_pct
        self._bars: list[tuple[float, float, float, float]] = []
        self._resistance_level: float | None = None

    def update(
        self,
        hour: int,
        minute: int,
        open_price: float,
        high: float,
        low: float,
        close: float,
    ) -> BtstDecision | None:
        """Append one OHLC bar and return a decision once two prior bars exist."""
        if high < max(open_price, close) or low > min(open_price, close):
            raise ValueError("bar prices are inconsistent")
        if open_price == 0.0:
            raise ValueError("open price must be non-zero")

        if minute in (0, 30):
            self._resistance_level = high
        breakout = self._resistance_level is not None and close > self._resistance_level

        self._bars.append((open_price, high, low, close))
        if len(self._bars) < 3:
            return None
        self._bars = self._bars[-3:]
        open_2, _, _, close_2 = self._bars[0]
        open_1, _, _, close_1 = self._bars[1]

        bullish_engulfing = (
            close > open_price
            and open_1 > close_1
            and close > open_1
            and open_price < close_1
        )
        # The source requires the middle candle to be both bearish and bullish.
        morning_star = (
            close_2 < open_2
            and close_1 < open_1
            and close > open_price
            and close_1 > open_1
        )
        three_white_soldiers = (
            close > open_price
            and close_1 > open_1
            and close_2 > open_2
            and close > close_1
            and close_1 > close_2
        )
        bullish_pattern = bullish_engulfing or morning_star or three_white_soldiers
        price_change_pct = (close - close_1) / close_1 * 100.0
        selected = (
            hour == self.selection_hour
            and minute == 0
            and self.selection_min_pct <= price_change_pct <= self.selection_max_pct
        )
        percentage_gain = (close - open_price) / open_price * 100.0
        overextended = (
            percentage_gain > self.overextended_max_pct
            or percentage_gain < self.overextended_min_pct
        )
        return BtstDecision(
            buy=bullish_pattern and selected and not overextended,
            sell=breakout and not overextended,
            bullish_engulfing=bullish_engulfing,
            morning_star=morning_star,
            three_white_soldiers=three_white_soldiers,
            selected=selected,
            overextended=overextended,
        )

    def reset(self) -> None:
        """Restore the model to its pre-data state."""
        self._bars.clear()
        self._resistance_level = None


class BtstHighProbabilityBreakoutStrategyConfig(ManagedStrategyConfig, frozen=True):
    """FMZ 489133 configuration with the original numeric signal defaults."""

    instrument_id: InstrumentId = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
    bar_type: BarType = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    selection_hour: int = 15
    selection_min_pct: float = 2.0
    selection_max_pct: float = 3.0
    overextended_max_pct: float = 5.0
    overextended_min_pct: float = -10.0
    quantity: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 12.0
    warmup_days: PositiveInt = 1
    trade_start_ns: int = 1


class BtstHighProbabilityBreakoutStrategy(Strategy):
    """Preserve the source long-only hourly signal and position lifecycle."""

    def __init__(self, config: BtstHighProbabilityBreakoutStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.model = BtstSignalModel(
            selection_hour=config.selection_hour,
            selection_min_pct=config.selection_min_pct,
            selection_max_pct=config.selection_max_pct,
            overextended_max_pct=config.overextended_max_pct,
            overextended_min_pct=config.overextended_min_pct,
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data: object) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, allow_orders: bool) -> None:
        timestamp = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        decision = self.model.update(
            hour=timestamp.hour,
            minute=timestamp.minute,
            open_price=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )
        if allow_orders and self._loss_stop_hit(bar.close.as_double()):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if not allow_orders or decision is None or self.instrument is None:
            return
        if decision.sell and self.portfolio.is_net_long(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if decision.buy and not self.portfolio.is_net_long(self.config.instrument_id):
            self._submit_long_entry(bar.close.as_double())

    def _submit_long_entry(self, price: float) -> None:
        """Submit the Pine fixed-quantity target through shared managed sizing."""
        assert self.instrument is not None
        quantity = self._managed_quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

    def _managed_quantity(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            requested_fraction = (
                float(self.config.quantity) * price * float(self.instrument.multiplier)
                / (equity * float(self.config.leverage))
            ) if equity > 0.0 else 0.0
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=min(requested_fraction, float(self.config.order_fraction)),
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
                quantity=quantity.as_double(), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="btst-high-probability-breakout", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="btst-high-probability-breakout", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional})
        return quantity

    def _loss_stop_hit(self, close: float) -> bool:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        if not positions or not self.portfolio.is_net_long(self.config.instrument_id):
            return False
        return close <= float(positions[0].avg_px_open) * (1.0 - float(self.config.stop_loss_pct) / 100.0)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.model.reset()
