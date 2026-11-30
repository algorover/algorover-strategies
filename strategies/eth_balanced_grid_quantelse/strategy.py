from __future__ import annotations

from collections import deque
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
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "eth-balanced-grid-quantelse"


def range_grid_signal(closes: list[float], lookback: int, band_pct: float) -> int:
    if len(closes) < lookback:
        return 0
    center = sum(closes[-lookback:]) / lookback
    if closes[-1] < center * (1.0 - band_pct):
        return 1
    if closes[-1] > center * (1.0 + band_pct):
        return -1
    return 0


class EthBalancedGridQuantelseConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    trend_bar_spec: str = "4-HOUR-LAST-EXTERNAL"
    veto_bar_spec: str = "1-HOUR-LAST-EXTERNAL"
    lookback: PositiveInt = 12
    band_pct: PositiveFloat = 0.028
    fast_period: PositiveInt = 20
    slow_period: PositiveInt = 50
    atr_period: PositiveInt = 14
    max_atr_pct: PositiveFloat = 0.06
    stop_loss_pct: PositiveFloat = 2.0
    take_profit_pct: PositiveFloat = 4.0
    trailing_stop_pct: PositiveFloat = 1.5
    cooldown_bars: PositiveInt = 4
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 120


class EthBalancedGridQuantelse(Strategy):
    """QuantElse ETH range grid gated by 4H EMA direction and 1H ATR veto.

    The alpha is a target-position grid rather than a resting-limit-order grid:
    a close beyond the rolling center band requests the opposite directional
    exposure, while the trend confirmation and volatility veto may suppress it.

    Managed runtime contract: one netting target position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A side
    change closes reduce-only first and opens only once flat with no working
    orders. The stop/take-profit/trailing exit cancels orders and latches
    reduce-only closes until actually flat. A position found without armed
    risk levels (e.g. after a restart) re-arms them from the actual average
    fill, or is closed reduce-only without a fill price.
    """

    def __init__(self, config: EthBalancedGridQuantelseConfig) -> None:
        super().__init__(config)
        if config.fast_period >= config.slow_period:
            raise ValueError("fast_period must be less than slow_period")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        if not 0.1 <= config.trailing_stop_pct < 100.0:
            raise ValueError("trailing_stop_pct must be in [0.1, 100)")
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.trend_bar_type = BarType.from_str(f"{config.instrument_id}-{config.trend_bar_spec}")
        self.veto_bar_type = BarType.from_str(f"{config.instrument_id}-{config.veto_bar_spec}")
        self._closes: deque[float] = deque(maxlen=int(config.lookback))
        self._fast = ExponentialMovingAverage(int(config.fast_period))
        self._slow = ExponentialMovingAverage(int(config.slow_period))
        self._atr = AverageTrueRange(int(config.atr_period))
        self._trend_direction = 0
        self._vetoed = True
        self._peak = self._trough = 0.0
        self._stop_price = self._take_profit = 0.0
        self._cooldown_remaining = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        for bar_type in {self.signal_bar_type, self.trend_bar_type, self.veto_bar_type}:
            self.request_bars(bar_type, start=start)
            self.subscribe_bars(bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type != self.signal_bar_type:
            self._advance(bar, trade=False)
            return
        # A side change that could not open before the next bar is stale.
        self._pending_reversal = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        risk_hit = self._manage_risk(bar, is_long, is_short)
        signal = self._advance(bar, trade=True)
        if self._exit_pending or risk_hit:
            self._run_exit_latch(is_long, is_short)
            return
        if self._has_pending():
            return
        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1
            return
        if signal == 0:
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_risk()
            return
        close = bar.close.as_double()
        if signal > 0 and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            else:
                self._open(OrderSide.BUY, close)
        elif signal < 0 and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            else:
                self._open(OrderSide.SELL, close)

    def _open(self, side: OrderSide, price: float) -> None:
        if self._enter(side, price):
            self._arm_risk(long=side == OrderSide.BUY, price=price)

    def _advance(self, bar: Bar, *, trade: bool) -> int:
        if bar.bar_type == self.trend_bar_type:
            close = bar.close.as_double()
            self._fast.update_raw(close)
            self._slow.update_raw(close)
            if self._fast.initialized and self._slow.initialized:
                fast, slow = float(self._fast.value), float(self._slow.value)
                self._trend_direction = 1 if fast > slow else -1 if fast < slow else 0
        if bar.bar_type == self.veto_bar_type:
            close = bar.close.as_double()
            self._atr.handle_bar(bar)
            self._vetoed = not self._atr.initialized or float(self._atr.value) / max(close, 1e-12) >= float(self.config.max_atr_pct)
        if bar.bar_type != self.signal_bar_type:
            return 0
        self._closes.append(bar.close.as_double())
        if not trade:
            return 0
        alpha = range_grid_signal(list(self._closes), int(self.config.lookback), float(self.config.band_pct))
        return alpha if alpha != 0 and alpha == self._trend_direction and not self._vetoed else 0

    # ------------------------------------------------------------ order state

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)) + list(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _has_pending(self) -> bool:
        return bool(self._open_orders())

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_fill(self) -> float:
        return max((float(p.avg_px_open) for p in self._open_positions()), default=0.0)

    # ------------------------------------------------------------ risk exits

    def _manage_risk(self, bar: Bar, is_long: bool, is_short: bool) -> bool:
        if (not is_long and not is_short) or self._exit_pending:
            return False
        if self._stop_price <= 0.0:
            # No armed levels for a live position (restart): re-arm from the actual fill.
            average = self._average_fill()
            if average <= 0.0:
                return True
            self._arm_risk(long=is_long, price=average)
        high, low = bar.high.as_double(), bar.low.as_double()
        if is_long:
            self._peak = max(self._peak, high)
            trailing = self._peak * (1.0 - float(self.config.trailing_stop_pct) / 100.0)
            hit = low <= self._stop_price or high >= self._take_profit or low <= trailing
        else:
            self._trough = min(self._trough or low, low)
            trailing = self._trough * (1.0 + float(self.config.trailing_stop_pct) / 100.0)
            hit = high >= self._stop_price or low <= self._take_profit or high >= trailing
        if hit:
            self._clear_risk()
            self._cooldown_remaining = int(self.config.cooldown_bars)
        return hit

    def _arm_risk(self, *, long: bool, price: float) -> None:
        stop, take = float(self.config.stop_loss_pct) / 100.0, float(self.config.take_profit_pct) / 100.0
        self._peak = self._trough = price
        self._stop_price = price * (1.0 - stop if long else 1.0 + stop)
        self._take_profit = price * (1.0 + take if long else 1.0 - take)

    def _clear_risk(self) -> None:
        self._peak = self._trough = self._stop_price = self._take_profit = 0.0

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self._clear_risk()
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    # --------------------------------------------------------------- openings

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, price)
        self._clear_risk()
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_reversal = None
        self._open(*pending)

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
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        for bar_type in {self.signal_bar_type, self.trend_bar_type, self.veto_bar_type}:
            self.unsubscribe_bars(bar_type)

    def on_reset(self) -> None:
        self._closes.clear(); self._fast.reset(); self._slow.reset(); self._atr.reset()
        self._trend_direction = 0; self._vetoed = True; self._cooldown_remaining = 0
        self._clear_risk()
        self._pending_reversal = None
        self._exit_pending = False
