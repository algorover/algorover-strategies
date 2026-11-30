"""FMZ Ichimoku cloud cross strategy evaluated on completed daily bars."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from typing import Sequence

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
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ichimoku-cloud-quant-strategy"


@dataclass(frozen=True)
class SignalState:
    """Signal result for one completed bar.

    The booleans map directly to Pine entry and exit conditions. Risk exits use
    the completed-bar close, matching the source strategy.
    """

    enter_long: bool = False
    exit_long: bool = False
    enter_short: bool = False
    exit_short: bool = False


def _donchian_midpoint(
    highs: Sequence[float],
    lows: Sequence[float],
    end: int,
    period: int,
) -> float:
    """Return the Donchian midpoint for the window ending at ``end``."""
    start = end - period + 1
    return (max(highs[start : end + 1]) + min(lows[start : end + 1])) / 2.0


def _option_matches(option: str, strength: str, direction: str) -> bool:
    """Return whether a Pine signal-selection label includes the strength."""
    if option == "None" or not option.startswith(direction):
        return False
    selection = option[len(direction) :].strip()
    if selection == "All":
        return True
    return strength in selection.split(" and ")


def _risk_exit(
    *,
    side: str,
    close: float,
    entry: float,
    take_profit_pct: float,
    stop_loss_pct: float,
) -> bool:
    """Return whether the completed-bar close reaches an enabled risk exit."""
    if side == "Long":
        move_pct = (close - entry) * 100.0 / entry
        take_profit = take_profit_pct > 0.0 and move_pct >= take_profit_pct
        stop_loss = stop_loss_pct > 0.0 and move_pct <= -stop_loss_pct
    else:
        move_pct = (entry - close) * 100.0 / entry
        take_profit = take_profit_pct > 0.0 and move_pct >= take_profit_pct
        stop_loss = stop_loss_pct > 0.0 and move_pct <= -stop_loss_pct
    return take_profit or stop_loss


def evaluate_signal(
    *,
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    trading_mode: str,
    entry_signal_long: str,
    exit_signal_long: str,
    entry_signal_short: str,
    exit_signal_short: str,
    tenkan_periods: int,
    kijun_periods: int,
    chikou_periods: int,
    displacement: int,
) -> SignalState:
    """Evaluate source-equivalent cross and displaced-cloud signals."""
    required = max(tenkan_periods, kijun_periods, chikou_periods + displacement - 1)
    if len(closes) < required:
        return SignalState()

    current = len(closes) - 1
    previous = current - 1
    cloud_end = current - displacement + 1

    tenkan = _donchian_midpoint(highs, lows, current, tenkan_periods)
    kijun = _donchian_midpoint(highs, lows, current, kijun_periods)
    previous_tenkan = _donchian_midpoint(highs, lows, previous, tenkan_periods)
    previous_kijun = _donchian_midpoint(highs, lows, previous, kijun_periods)
    cloud_tenkan = _donchian_midpoint(highs, lows, cloud_end, tenkan_periods)
    cloud_kijun = _donchian_midpoint(highs, lows, cloud_end, kijun_periods)
    senkou_a = (cloud_tenkan + cloud_kijun) / 2.0
    senkou_b = _donchian_midpoint(highs, lows, cloud_end, chikou_periods)

    bullish_cross = tenkan > kijun and previous_tenkan <= previous_kijun
    bearish_cross = tenkan < kijun and previous_tenkan >= previous_kijun

    bullish_strength = None
    if bullish_cross:
        if tenkan > senkou_a and tenkan > senkou_b:
            bullish_strength = "Strong"
        elif tenkan < senkou_a and tenkan < senkou_b:
            bullish_strength = "Weak"
        elif (tenkan > senkou_a and tenkan < senkou_b) or (
            tenkan < senkou_a and tenkan > senkou_b
        ):
            bullish_strength = "Neutral"

    bearish_strength = None
    if bearish_cross:
        if tenkan < senkou_a and tenkan < senkou_b:
            bearish_strength = "Strong"
        elif tenkan > senkou_a and tenkan > senkou_b:
            bearish_strength = "Weak"
        elif (tenkan > senkou_a and tenkan < senkou_b) or (
            tenkan < senkou_a and tenkan > senkou_b
        ):
            bearish_strength = "Neutral"

    return SignalState(
        enter_long=trading_mode == "Long"
        and bullish_strength is not None
        and _option_matches(entry_signal_long, bullish_strength, "Bullish"),
        exit_long=trading_mode == "Long"
        and bearish_strength is not None
        and _option_matches(exit_signal_long, bearish_strength, "Bearish"),
        enter_short=trading_mode == "Short"
        and bearish_strength is not None
        and _option_matches(entry_signal_short, bearish_strength, "Bearish"),
        exit_short=trading_mode == "Short"
        and bullish_strength is not None
        and _option_matches(exit_signal_short, bullish_strength, "Bullish"),
    )


class IchimokuCloudQuantStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable FMZ defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    trading_mode: str = "Long"
    entry_signal_long: str = "Bullish All"
    exit_signal_long: str = "Bearish Weak"
    entry_signal_short: str = "None"
    exit_signal_short: str = "None"
    take_profit_pct: float = 0.0
    tenkan_periods: PositiveInt = 9
    kijun_periods: PositiveInt = 26
    chikou_periods: PositiveInt = 52
    displacement: PositiveInt = 26
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 80


class IchimokuCloudQuantStrategy(Strategy):
    """Trade one directional position from Tenkan/Kijun cloud-strength signals.

    Managed runtime contract (V3): one netting position in the configured
    direction, sized by the shared capital-fraction decision against the Runtime
    exposure snapshot. ``stop_loss_pct`` is now required: it is checked from the
    actual average fill against completed-bar low/high, and a breach cancels
    orders and latches reduce-only closes until actually flat. The optional
    close-based ``take_profit_pct`` keeps the source semantics (0 disables).
    """

    def __init__(self, config: IchimokuCloudQuantStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        if config.take_profit_pct < 0.0:
            raise ValueError("take_profit_pct must be >= 0 (0 disables)")
        if config.trading_mode not in {"Long", "Short"}:
            raise ValueError("trading_mode must be Long or Short")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self._bars: deque[Bar] = deque(maxlen=512)

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._bars.append(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        self._bars.append(bar)
        if self._exit_pending or self._stop_breached(bar):
            self._run_exit_latch()
            return
        if self._has_active_orders():
            return

        bars = list(self._bars)
        signal = evaluate_signal(
            highs=[item.high.as_double() for item in bars],
            lows=[item.low.as_double() for item in bars],
            closes=[item.close.as_double() for item in bars],
            trading_mode=self.config.trading_mode,
            entry_signal_long=self.config.entry_signal_long,
            exit_signal_long=self.config.exit_signal_long,
            entry_signal_short=self.config.entry_signal_short,
            exit_signal_short=self.config.exit_signal_short,
            tenkan_periods=self.config.tenkan_periods,
            kijun_periods=self.config.kijun_periods,
            chikou_periods=self.config.chikou_periods,
            displacement=self.config.displacement,
        )
        close = bar.close.as_double()
        if self.config.trading_mode == "Long":
            if self.portfolio.is_net_long(self.config.instrument_id):
                if signal.exit_long or self._long_risk_exit(close):
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif signal.enter_long:
                self._enter(OrderSide.BUY, close)
        elif self.config.trading_mode == "Short":
            if self.portfolio.is_net_short(self.config.instrument_id):
                if signal.exit_short or self._short_risk_exit(close):
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif signal.enter_short:
                self._enter(OrderSide.SELL, close)

    def _has_active_orders(self) -> bool:
        """Return whether this strategy has an open or in-flight order."""
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _average_entry_price(self) -> float | None:
        """Return the source-equivalent average entry price when available."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return positions[0].avg_px_open

    def _long_risk_exit(self, close: float) -> bool:
        """Evaluate optional long take-profit and stop-loss at the bar close."""
        entry = self._average_entry_price()
        if entry is None:
            return False
        return _risk_exit(
            side="Long",
            close=close,
            entry=entry,
            take_profit_pct=self.config.take_profit_pct,
            stop_loss_pct=self.config.stop_loss_pct,
        )

    def _short_risk_exit(self, close: float) -> bool:
        """Evaluate optional short take-profit and stop-loss at the bar close."""
        entry = self._average_entry_price()
        if entry is None:
            return False
        return _risk_exit(
            side="Short",
            close=close,
            entry=entry,
            take_profit_pct=self.config.take_profit_pct,
            stop_loss_pct=self.config.stop_loss_pct,
        )

    # ------------------------------------------------------------ V3 order state

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(
            self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        ) + list(self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id))

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    # ------------------------------------------------------------ V3 risk exits

    def _stop_breached(self, bar: Bar) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        pct = float(self.config.stop_loss_pct)
        for position in self._open_positions():
            average = float(position.avg_px_open)
            if average <= 0.0:
                continue
            if position.is_long and bar.low.as_double() * 100.0 <= average * (100.0 - pct):
                return True
            if position.is_short and bar.high.as_double() * 100.0 >= average * (100.0 + pct):
                return True
        return False

    def _run_exit_latch(self) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._open_positions() and not self._open_orders():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._open_orders():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()

    # ------------------------------------------------------------ V3 openings

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def _qty(self, price: float) -> Quantity | None:
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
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
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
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
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._bars.clear()
        self._exit_pending = False
