from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "noros-price-channel-scalp-flip"


class NorosPriceChannelScalpFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    period: PositiveInt = 60
    allow_long: bool = True
    allow_short: bool = True
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class NorosPriceChannelScalpFlip(Strategy):
    """Noro price-channel volatility-band scalper with trend-filtered reversals.

    FMZ index 5312 (诺罗波动通道scalping策略Noros-Price-Channel-Scalping-Strategy.md).
    Computes close-based channel center plus distance SMA bands, keeps a sticky
    trend state, and enters long on two bearish bars in an uptrend or short on
    two bullish bars in a downtrend. Source ``period: 3h`` maps to
    ``1-HOUR-LAST-EXTERNAL`` (Binance no 3-HOUR); ``len=20`` rescaled to 60 bars.

    Changelog 2026-08-20: initial port; Pine entry qty filters preserved
    (long blocked when ``trend==-1``, short blocked when ``trend==1``).

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). An opposite signal closes reduce-only first and opens only
    in ``on_position_closed`` once flat with nothing pending. The source has no loss
    exit, so ``stop_loss_pct`` closes when a completed bar breaches that distance from
    the actual average entry (also after a restart); a net position without a strategy
    position record is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: NorosPriceChannelScalpFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.period)
        self._closes: deque[float] = deque(maxlen=length)
        self._distances: deque[float] = deque(maxlen=length)
        self._trend: int | None = None
        self._previous_bar_direction = 0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return
        close = bar.close.as_double()
        if signals["long"]:
            if is_short:
                self._flip(OrderSide.BUY, close)
            elif not is_long:
                self._enter(OrderSide.BUY, close)
        elif signals["short"]:
            if is_long:
                self._flip(OrderSide.SELL, close)
            elif not is_short:
                self._enter(OrderSide.SELL, close)

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        bar_direction = 1 if close > open_ else (-1 if close < open_ else 0)

        self._closes.append(close)
        if len(self._closes) < int(self.config.period):
            self._previous_bar_direction = bar_direction
            return None

        center = (max(self._closes) + min(self._closes)) / 2.0
        self._distances.append(abs(close - center))
        if len(self._distances) < int(self.config.period):
            self._previous_bar_direction = bar_direction
            return None

        dist_sma = sum(self._distances) / float(len(self._distances))
        high_band = center + dist_sma
        low_band = center - dist_sma

        if close < low_band and high < high_band:
            self._trend = -1
        elif close > high_band and low > low_band:
            self._trend = 1

        trend = self._trend
        avg_entry = self._average_entry_price()
        two_bearish = bar_direction == -1 and self._previous_bar_direction == -1
        two_bullish = bar_direction == 1 and self._previous_bar_direction == 1

        up7 = trend == 1 and two_bearish
        dn7 = (
            trend == 1
            and two_bullish
            and avg_entry is not None
            and close > avg_entry
        )
        up8 = (
            trend == -1
            and two_bearish
            and avg_entry is not None
            and close < avg_entry
        )
        dn8 = trend == -1 and two_bullish

        long_signal = (
            self.config.allow_long
            and trend != -1
            and (up7 or up8)
        )
        short_signal = (
            self.config.allow_short
            and trend != 1
            and (dn7 or dn8)
        )
        self._previous_bar_direction = bar_direction

        if not trade:
            return None
        return {"long": long_signal, "short": short_signal}

    def _average_entry_price(self) -> float | None:
        if self.cache is None:
            return None
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price, contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(float(self.instrument.min_quantity)
                              if self.instrument.min_quantity is not None else None),
                min_notional=(float(self.instrument.min_notional)
                              if self.instrument.min_notional is not None else None),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._distances.clear()
        self._trend = None
        self._previous_bar_direction = 0
        self._exit_pending = False
        self._deferred_entry = None
