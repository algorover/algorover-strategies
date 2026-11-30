from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ha-tier-target-trail-flip"


class HaTierTargetTrailFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    initial_target_usdt: PositiveFloat = 10000.0
    initial_stop_usdt: PositiveFloat = 3000.0
    enable_second_entries: bool = True
    second_target_usdt: PositiveFloat = 5000.0
    second_stop_usdt: PositiveFloat = 2000.0
    use_trail_first: bool = True
    profit_trail_step_usdt: PositiveFloat = 1500.0
    use_target_zone_first: bool = True
    target_zone_threshold_usdt: PositiveFloat = 1000.0
    target_increase_step_usdt: PositiveFloat = 2000.0
    use_trail_second: bool = True
    use_target_zone_second: bool = True
    target_zone_threshold_second_usdt: PositiveFloat = 1000.0
    target_increase_step_second_usdt: PositiveFloat = 2000.0
    stop_loss_pct: PositiveFloat = 15.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.42


class HaTierTargetTrailFlip(Strategy):
    """Heikin-Ashi tiered targets, breakeven lock, target zones, and trailing stops.

    FMZ index 3881 (Multi-Tiered-Target-and-Trailing-Stop-Strategy.md).
    Executable Pine: HA bullish ``haClose > haOpen and haClose > haClose[1]`` entry;
    first target moves stop to breakeven, optional target-zone extension and trail;
    second entries after first target when enabled. Pine dollar ``initialTarget`` /
    ``initialStopLoss`` etc. are USDT price offsets (not account fractions).
    Source ``period: 2d`` (Binance no 2d) → ``1-DAY-LAST-EXTERNAL``.
    - 2026-08-17: Replace mistaken ``_pct`` defaults with Pine USDT offsets.

    Opening orders go only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot; entries (first or second tier) only open while flat,
    one position at a time. The added ``stop_loss_pct`` loss exit (not in the source;
    the USDT offsets can be far outside the instrument price) closes reduce-only when a
    completed bar breaches the percentage from the actual average entry price, then
    latches (cancel open orders, keep closing) until flat with nothing pending. After a
    restart without recorded tier state it is rebuilt from ``avg_px_open``; a net
    position without a strategy position record is closed. As in the port, bars that
    arrive while an order is pending do not advance the Heikin-Ashi state.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit,
    exit latch and restart state rebuild.
    """

    def __init__(self, config: HaTierTargetTrailFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        for name in ("initial_stop_usdt", "second_stop_usdt", "profit_trail_step_usdt"):
            if getattr(config, name) < 0.01:
                raise ValueError(f"{name} must be at least 0.01")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ha_open: float | None = None
        self._prev_ha_close: float | None = None
        self._highest_price = 0.0
        self._lowest_price = 0.0
        self._base_price = 0.0
        self._target_level = 0.0
        self._stop_level = 0.0
        self._first_target_hit = False
        self._trade_direction = "none"
        self._is_second_entry = False
        self._in_target_zone = False
        self._exit_pending = False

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
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        pending = self._has_pending()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        orphan = in_position and not self._exit_pending and not self._restore_state(is_long=is_long)
        stop_hit = in_position and (orphan or self._stop_hit(high, low, is_long=is_long))
        if self._exit_pending or stop_hit:
            self._reset_state()
            if self._latch_exit(in_position):
                if not pending:
                    self._advance(bar, trade=False)
                return
            is_long = is_short = False
        if pending:
            return
        signals = self._advance(bar, trade=True)
        if signals is None:
            return

        if is_long:
            self._manage_long(high, low)
        elif is_short:
            self._manage_short(high, low)

        if not self.portfolio.is_net_long(trade_id) and not self.portfolio.is_net_short(trade_id):
            if signals["long"]:
                self._enter("long", close, high, low)
            elif signals["short"]:
                self._enter("short", close, high, low)

    def _ha_values(self, bar: Bar) -> tuple[float, float, float, float]:
        o = bar.open.as_double()
        h = bar.high.as_double()
        l = bar.low.as_double()
        c = bar.close.as_double()
        ha_close = (o + h + l + c) / 4.0
        if self._ha_open is None:
            ha_open = (o + c) / 2.0
        else:
            ha_open = (self._ha_open + (self._prev_ha_close or ha_close)) / 2.0
        ha_high = max(h, ha_open, ha_close)
        ha_low = min(l, ha_open, ha_close)
        return ha_open, ha_close, ha_high, ha_low

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        ha_open, ha_close, _, _ = self._ha_values(bar)
        prev_ha_close = self._prev_ha_close
        self._ha_open = ha_open
        self._prev_ha_close = ha_close
        if prev_ha_close is None or not trade:
            return None
        bullish = ha_close > ha_open and ha_close > prev_ha_close
        bearish = ha_close < ha_open and ha_close < prev_ha_close
        allow_second = self.config.enable_second_entries and self._first_target_hit
        long_cond = bullish and (
            self._trade_direction != "long" or allow_second
        )
        short_cond = bearish and (
            self._trade_direction != "short" or allow_second
        )
        return {"long": long_cond, "short": short_cond}

    def _enter(self, side: str, close: float, high: float, low: float) -> None:
        qty = self._qty(close)
        if qty is None:
            return
        self._trade_direction = side
        self._base_price = close
        if self._first_target_hit:
            target_offset = float(self.config.second_target_usdt)
            stop_offset = float(self.config.second_stop_usdt)
            self._is_second_entry = True
        else:
            target_offset = float(self.config.initial_target_usdt)
            stop_offset = float(self.config.initial_stop_usdt)
            self._is_second_entry = False
        if side == "long":
            self._target_level = close + target_offset
            self._stop_level = close - stop_offset
            self._highest_price = high
        else:
            self._target_level = close - target_offset
            self._stop_level = close + stop_offset
            self._lowest_price = low
        self._in_target_zone = False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if side == "long" else OrderSide.SELL,
                quantity=qty,
            ),
        )

    def _restore_state(self, *, is_long: bool) -> bool:
        """Rebuild tier state from avg_px_open after a restart; False without a strategy record."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        if self._trade_direction != "none":
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        self._trade_direction = "long" if is_long else "short"
        self._base_price = entry
        self._first_target_hit = False
        self._is_second_entry = False
        self._in_target_zone = False
        if is_long:
            self._target_level = entry + float(self.config.initial_target_usdt)
            self._stop_level = entry - float(self.config.initial_stop_usdt)
            self._highest_price = entry
        else:
            self._target_level = entry - float(self.config.initial_target_usdt)
            self._stop_level = entry + float(self.config.initial_stop_usdt)
            self._lowest_price = entry
        return True

    def _manage_long(self, high: float, low: float) -> None:
        self._highest_price = max(self._highest_price, high)
        if self._is_second_entry:
            zone_thr = float(self.config.target_zone_threshold_second_usdt)
            self._in_target_zone = self.config.use_target_zone_second and high >= self._target_level - zone_thr
            if self._in_target_zone and self.config.use_target_zone_second:
                self._target_level += float(self.config.target_increase_step_second_usdt)
            if self.config.use_trail_second:
                trail = float(self.config.profit_trail_step_usdt)
                self._stop_level = max(self._stop_level, self._highest_price - trail)
            if low <= self._stop_level:
                self._close_all_state()
        else:
            initial_target = float(self.config.initial_target_usdt)
            if not self._first_target_hit and high >= self._base_price + initial_target:
                self._first_target_hit = True
                self._stop_level = self._base_price
                if self.config.use_trail_first:
                    self._target_level = high + float(self.config.target_increase_step_usdt)
            elif self._first_target_hit:
                if self.config.use_trail_first:
                    zone_thr = float(self.config.target_zone_threshold_usdt)
                    self._in_target_zone = self.config.use_target_zone_first and high >= self._target_level - zone_thr
                    if self._in_target_zone and self.config.use_target_zone_first:
                        self._target_level += float(self.config.target_increase_step_usdt)
                    trail = float(self.config.profit_trail_step_usdt)
                    self._stop_level = max(self._base_price, self._highest_price - trail)
            else:
                self._target_level = self._base_price + initial_target
                self._stop_level = self._base_price - float(self.config.initial_stop_usdt)
            if low <= self._stop_level:
                self._close_all_state()

    def _manage_short(self, high: float, low: float) -> None:
        self._lowest_price = min(self._lowest_price, low)
        if self._is_second_entry:
            zone_thr = float(self.config.target_zone_threshold_second_usdt)
            self._in_target_zone = self.config.use_target_zone_second and low <= self._target_level + zone_thr
            if self._in_target_zone and self.config.use_target_zone_second:
                self._target_level -= float(self.config.target_increase_step_second_usdt)
            if self.config.use_trail_second:
                trail = float(self.config.profit_trail_step_usdt)
                self._stop_level = min(self._stop_level, self._lowest_price + trail)
            if high >= self._stop_level:
                self._close_all_state()
        else:
            initial_target = float(self.config.initial_target_usdt)
            if not self._first_target_hit and low <= self._base_price - initial_target:
                self._first_target_hit = True
                self._stop_level = self._base_price
                if self.config.use_trail_first:
                    self._target_level = low - float(self.config.target_increase_step_usdt)
            elif self._first_target_hit:
                if self.config.use_trail_first:
                    zone_thr = float(self.config.target_zone_threshold_usdt)
                    self._in_target_zone = self.config.use_target_zone_first and low <= self._target_level + zone_thr
                    if self._in_target_zone and self.config.use_target_zone_first:
                        self._target_level -= float(self.config.target_increase_step_usdt)
                    trail = float(self.config.profit_trail_step_usdt)
                    self._stop_level = min(self._base_price, self._lowest_price + trail)
            else:
                self._target_level = self._base_price - initial_target
                self._stop_level = self._base_price + float(self.config.initial_stop_usdt)
            if high >= self._stop_level:
                self._close_all_state()

    def _close_all_state(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._reset_state()

    def _reset_state(self) -> None:
        self._highest_price = 0.0
        self._lowest_price = 0.0
        self._base_price = 0.0
        self._target_level = 0.0
        self._stop_level = 0.0
        self._first_target_hit = False
        self._trade_direction = "none"
        self._is_second_entry = False
        self._in_target_zone = False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ha_open = None
        self._prev_ha_close = None
        self._reset_state()
        self._exit_pending = False
