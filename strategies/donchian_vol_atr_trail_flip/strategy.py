from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _get_trail_stop(pct_rise: float, largest: float) -> float:
    if pct_rise > 1.6:
        scale = 0.8
    elif pct_rise >= 1.4:
        scale = 0.85
    elif pct_rise >= 1.3:
        scale = 0.9
    else:
        scale = 0.93
    return scale * largest


STRATEGY_SLUG = "donchian-vol-atr-trail-flip"


class DonchianVolAtrTrailFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    channel_length: PositiveInt = 40
    atr_mult: PositiveFloat = 3.0
    volume_threshold: PositiveFloat = 120.0
    stop_ticks: PositiveInt = 5
    base_year: PositiveInt = 2000
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DonchianVolAtrTrailFlip(Strategy):
    """Donchian stop-entry with volume filter, ATR trail, and adverse-body exit.

    FMZ index 4485 (布林带突破交易策略Bollinger-Band-Breakout-Trading-Strategy.md).
    Title says Bollinger; executable Pine is Donchian ``highest(high)/lowest(low)``
    stop orders at channel ± 5 ticks, armed only when flat, year > base_year, and
    ``volume / sma(volume, length) * 100 >= volume_threshold``. Pine evaluates the
    prior bar's stop against the next bar before cancelling. Long ATR trail ratchets
    and switches to a close-based percent trail after a 1.3× run-up; short uses the
    ATR ratchet only.     Adverse candle body ≥ 2/3 of ATR distance closes the position. Pine also
    ``strategy.close`` when the ratcheted stop sits above ``high`` (long) or below
    ``low`` (short). Source ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``. Pine risk-based ``contracts``
    (equity × R / ATR) replaced with ``notional_fraction``. Auto-adjust R is unused
    at the Pine default ``adoptR=false`` and is omitted because it only sized qty.

    Managed runtime: stop entries are armed only while flat, so an entry fires only when
    the account is actually flat with no pending orders and no exit in progress; the
    unreachable same-bar reverse branch is removed. Opening orders go through the shared
    capital-fraction decision with the Runtime exposure snapshot. Every exit (ATR stop
    from the actual average entry, adverse body, stop-above-bar) cancels open orders and
    closes reduce-only through a latch that holds until actually flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, flat-only entries and
    exit latch.
    """

    def __init__(self, config: DonchianVolAtrTrailFlipConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.channel_length)
        self._highs: deque[float] = deque(maxlen=length)
        self._lows: deque[float] = deque(maxlen=length)
        self._volumes: deque[float] = deque(maxlen=length)
        self._atr = AverageTrueRange(length, ma_type=MovingAverageType.WILDER)
        self._armed_long: float | None = None
        self._armed_short: float | None = None
        self._rbs: float | None = None
        self._rss: float | None = None
        self._entry_price: float | None = None
        self._largest_close: float = -1.0
        self._in_pos_bars: int = 0
        self._prev_close: float | None = None
        self._just_opened: int = 0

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
            state = self._advance(data, trade=False)
            if state is not None:
                self._arm_stops(state, flat=True, bar=data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        opened = 0
        if self._exit_pending:
            self._continue_exit()
        if (
            not self._exit_pending
            and not self._has_pending()
            and self.portfolio.is_flat(self.config.instrument_id)
        ):
            long_hit = self._armed_long is not None and high >= self._armed_long
            short_hit = self._armed_short is not None and low <= self._armed_short
            if long_hit and self.config.allow_long:
                opened = 1 if self._enter(OrderSide.BUY, close) else 0
            elif short_hit and self.config.allow_short:
                opened = -1 if self._enter(OrderSide.SELL, close) else 0
        self._armed_long = None
        self._armed_short = None
        if opened != 0:
            self._entry_price = close
            self._largest_close = -1.0
            self._in_pos_bars = 1
            self._just_opened = opened

        state = self._advance(bar, trade=True)
        if state is None:
            self._prev_close = close
            return

        trailstop, _up_bound, _down_bound, _has_vol = state
        is_long = self.portfolio.is_net_long(self.config.instrument_id) or opened == 1
        is_short = self.portfolio.is_net_short(self.config.instrument_id) or opened == -1
        self._refresh_stops(close, trailstop, is_long=is_long, is_short=is_short, just_opened=opened)

        open_px = bar.open.as_double()
        buy_run = 0.0 if close > open_px else open_px - close
        sell_run = 0.0 if open_px > close else close - open_px
        avg = self._avg_px() or self._entry_price or close
        pct_rise = self._largest_close / avg if avg else 0.0

        if is_long and buy_run >= trailstop * 2.0 / 3.0 and pct_rise < 1.3:
            self._begin_exit()
            self._reset_trail()
            is_long = False
        elif is_short and sell_run >= trailstop * 2.0 / 3.0:
            self._begin_exit()
            self._reset_trail()
            is_short = False

        if is_long and self._rbs is not None and self._rbs > high:
            self._begin_exit()
            self._reset_trail()
            is_long = False
        elif is_short and self._rss is not None and self._rss < low:
            self._begin_exit()
            self._reset_trail()
            is_short = False

        if is_long and self._rbs is not None and low <= self._rbs:
            self._begin_exit()
            self._reset_trail()
            is_long = False
        elif is_short and self._rss is not None and high >= self._rss:
            self._begin_exit()
            self._reset_trail()
            is_short = False

        if is_long or is_short:
            self._in_pos_bars += 0 if opened != 0 else 1
        else:
            self._reset_trail()

        self._arm_stops(state, flat=not is_long and not is_short, bar=bar)
        self._prev_close = close
        self._just_opened = 0

    def _begin_exit(self) -> None:
        """Latch an exit: cancel open orders and close reduce-only until actually flat."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _continue_exit(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        if not self.portfolio.is_flat(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[float, float, float, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._volumes.append(volume)
        self._atr.update_raw(high, low, close)
        length = int(self.config.channel_length)
        if len(self._highs) < length or not self._atr.initialized:
            return None
        up_bound = max(self._highs)
        down_bound = min(self._lows)
        vol_sma = sum(self._volumes) / length
        has_vol = vol_sma > 0.0 and (volume / vol_sma * 100.0) >= float(self.config.volume_threshold)
        trailstop = float(self._atr.value) * float(self.config.atr_mult)
        if not trade:
            return trailstop, up_bound, down_bound, has_vol
        return trailstop, up_bound, down_bound, has_vol

    def _arm_stops(self, state: tuple[float, float, float, bool], *, flat: bool, bar: Bar) -> None:
        _trailstop, up_bound, down_bound, has_vol = state
        if self.instrument is None or not flat or not has_vol:
            return
        year = datetime.fromtimestamp(bar.ts_event / 1e9, tz=timezone.utc).year
        if year <= int(self.config.base_year):
            return
        tick = float(self.instrument.price_increment) * int(self.config.stop_ticks)
        if self.config.allow_long:
            self._armed_long = up_bound + tick
        if self.config.allow_short:
            self._armed_short = down_bound - tick

    def _refresh_stops(
        self,
        close: float,
        trailstop: float,
        *,
        is_long: bool,
        is_short: bool,
        just_opened: int,
    ) -> None:
        real_buy_stop = close - trailstop
        real_sell_stop = close + trailstop
        avg = self._avg_px() or self._entry_price or close
        if is_long:
            if just_opened == 1 or self._in_pos_bars <= 1:
                self._largest_close = -1.0
                self._rbs = avg - trailstop
            else:
                if close > self._largest_close:
                    self._largest_close = close
                pct_rise = self._largest_close / avg if avg else 0.0
                if pct_rise >= 1.3:
                    self._rbs = _get_trail_stop(pct_rise, self._largest_close)
                elif (
                    self._rbs is not None
                    and real_buy_stop > self._rbs
                    and self._prev_close is not None
                    and close > self._prev_close
                ):
                    self._rbs = real_buy_stop
            self._rss = real_sell_stop
        elif is_short:
            if just_opened == -1 or self._in_pos_bars <= 1:
                self._rss = avg + trailstop
            elif (
                self._rss is not None
                and real_sell_stop < self._rss
                and self._prev_close is not None
                and close < self._prev_close
            ):
                self._rss = real_sell_stop
            self._rbs = real_buy_stop
        else:
            self._rbs = real_buy_stop
            self._rss = real_sell_stop

    def _reset_trail(self) -> None:
        self._entry_price = None
        self._largest_close = -1.0
        self._in_pos_bars = 0
        self._just_opened = 0

    def _avg_px(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return self._entry_price
        return float(positions[0].avg_px_open)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._highs.clear()
        self._lows.clear()
        self._volumes.clear()
        self._atr.reset()
        self._armed_long = None
        self._armed_short = None
        self._rbs = None
        self._rss = None
        self._prev_close = None
        self._reset_trail()
