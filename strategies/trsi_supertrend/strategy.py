from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "trsi-supertrend"


class TrsiSupertrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 14
    oversold: PositiveFloat = 35.0
    overbought: PositiveFloat = 70.0
    st_multiplier: PositiveFloat = 4.0
    st_period: PositiveInt = 10
    stop_loss_pct: PositiveFloat = 25.0
    take_profit_pct_1: PositiveFloat = 2.0
    take_profit_pct_2: PositiveFloat = 4.0
    take_profit_pct_3: PositiveFloat = 6.0
    take_profit_pct_4: PositiveFloat = 8.0
    take_profit_fraction_1: PositiveFloat = 0.25
    take_profit_fraction_2: PositiveFloat = 0.25
    take_profit_fraction_3: PositiveFloat = 0.25
    take_profit_fraction_4: PositiveFloat = 0.25
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class TrsiSupertrend(Strategy):
    """FMZ SuperTREX port: weekly forward-filled RSI plus entry-anchored SuperTrend.

    Despite the TRSI title, Pine uses ``rsi(fixnan(weekly_close), 14)`` with
    crossover/crossunder levels. SuperTrend bands ratchet from the last RSI
    signal price (``last_open_long``), not HL2. Four staged ``strategy.exit``
    profit legs are modeled as sequential partial reduce-only closes at 2/4/6/8%
    of average entry; mintick ``loss`` becomes a percent stop. Same-bar flips
    when close crosses the SuperTrend line against the current net side.

    2026-08-12: Ratchet up/down bands from prior-bar entry anchors; nz short anchor is 0.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). The
    constant four-leg take-profit arrays are expanded to scalar parameters. The percent
    stop is measured from the actual average fill and latches reduce-only closes until
    flat with nothing pending. A flip closes reduce-only first and opens the new side
    only in ``on_position_closed`` once the account is flat with no pending orders.
    Nautilus ``RelativeStrengthIndex`` reports 0-1 while ``oversold``/``overbought`` are
    on the Pine 0-100 scale; the signal logic is kept unchanged (owner decision).
    """

    def __init__(self, config: TrsiSupertrendConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        for fraction in self._take_profit_fractions():
            if not 0.0 < fraction <= 1.0:
                raise ValueError("take_profit_fraction_* must be in (0, 1]")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.rsi = RelativeStrengthIndex(config.rsi_period, ma_type=MovingAverageType.WILDER)
        self.atr = AverageTrueRange(config.st_period, ma_type=MovingAverageType.WILDER)
        self._weekly_close: float | None = None
        self._week_key: tuple[int, int] | None = None
        self._prev_rsi: float | None = None
        self._last_open_long: float | None = None
        self._last_open_short: float | None = None
        self._prev_last_open_long: float | None = None
        self._prev_last_open_short: float | None = None
        self._up_trend = 0.0
        self._down_trend = 0.0
        self._trend = 1
        self._prev_up_trend = 0.0
        self._prev_down_trend = 0.0
        self._prev_st_line: float | None = None
        self._prev_close: float | None = None
        self._tp_stage = 0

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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._signals(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        side = None
        if signals["long"] and self.config.allow_long and not is_long:
            side = OrderSide.BUY
        elif signals["short"] and self.config.allow_short and not is_short:
            side = OrderSide.SELL
        if side is not None and in_position:
            # Close reduce-only first; the new side opens only once actually flat.
            self._reset_trade_state()
            self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        if in_position:
            self._take_profits(bar, is_long)
            return
        if side is not None:
            self._reset_trade_state()
            self._enter(side, close)

    def _signals(self, bar: Bar) -> dict[str, bool] | None:
        prev_close = self._prev_close
        prev_st = self._prev_st_line
        buy, sell = self._update(bar)
        if (
            prev_close is None
            or prev_st is None
            or not self.rsi.initialized
            or not self.atr.initialized
        ):
            return None
        return {"long": buy, "short": sell, "exit_long": False, "exit_short": False}

    def _update(self, bar: Bar) -> tuple[bool, bool]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        dt = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        iso = dt.isocalendar()
        year_week = (iso.year, iso.week)
        if self._week_key != year_week:
            self._weekly_close = close
            self._week_key = year_week
        weekly_price = self._weekly_close if self._weekly_close is not None else close
        prev_rsi = self.rsi.value if self.rsi.initialized else None
        self.rsi.update_raw(weekly_price)
        rsi_val = self.rsi.value if self.rsi.initialized else None
        long_sig = (
            prev_rsi is not None
            and rsi_val is not None
            and prev_rsi <= float(self.config.oversold)
            and rsi_val > float(self.config.oversold)
        )
        short_sig = (
            prev_rsi is not None
            and rsi_val is not None
            and prev_rsi >= float(self.config.overbought)
            and rsi_val < float(self.config.overbought)
        )
        if long_sig:
            self._last_open_long = close
        if short_sig:
            self._last_open_short = close
        self.atr.update_raw(high, low, close)
        buy = sell = False
        if self.atr.initialized and self._last_open_long is not None:
            entry_value = self._last_open_long
            entry_value1 = self._last_open_short if self._last_open_short is not None else 0.0
            up_lev = entry_value - float(self.config.st_multiplier) * self.atr.value
            dn_lev = entry_value1 + float(self.config.st_multiplier) * self.atr.value
            self._prev_up_trend = self._up_trend
            self._prev_down_trend = self._down_trend
            entry_prev = (
                self._prev_last_open_long if self._prev_last_open_long is not None else 0.0
            )
            if entry_prev > self._prev_up_trend:
                self._up_trend = max(up_lev, self._prev_up_trend)
            else:
                self._up_trend = up_lev
            entry1_prev = (
                self._prev_last_open_short if self._prev_last_open_short is not None else 0.0
            )
            if entry1_prev < self._prev_down_trend:
                self._down_trend = min(dn_lev, self._prev_down_trend)
            else:
                self._down_trend = dn_lev
            if close > self._prev_down_trend:
                self._trend = 1
            elif close < self._prev_up_trend:
                self._trend = -1
            st_line = self._up_trend if self._trend == 1 else self._down_trend
            prev_st = self._prev_st_line if self._prev_st_line is not None else st_line
            if self._prev_close is not None:
                buy = self._prev_close <= prev_st and close > st_line
                sell = self._prev_close >= prev_st and close < st_line
            self._prev_st_line = st_line
        self._prev_last_open_long = self._last_open_long
        self._prev_last_open_short = self._last_open_short
        self._prev_close = close
        return buy, sell

    def _take_profit_pcts(self) -> tuple[float, float, float, float]:
        c = self.config
        return (float(c.take_profit_pct_1), float(c.take_profit_pct_2),
                float(c.take_profit_pct_3), float(c.take_profit_pct_4))

    def _take_profit_fractions(self) -> tuple[float, float, float, float]:
        c = self.config
        return (float(c.take_profit_fraction_1), float(c.take_profit_fraction_2),
                float(c.take_profit_fraction_3), float(c.take_profit_fraction_4))

    def _take_profits(self, bar: Bar, is_long: bool) -> None:
        """Staged reduce-only partial closes at the take-profit targets from the actual fill."""
        entry = self._entry_price()
        if entry is None:
            return
        close = bar.close.as_double()
        targets = self._take_profit_pcts()
        fractions = self._take_profit_fractions()
        while self._tp_stage < len(targets):
            target = targets[self._tp_stage]
            fraction = fractions[self._tp_stage]
            ratio = target / 100.0
            hit = close >= entry * (1.0 + ratio) if is_long else close <= entry * (1.0 - ratio)
            if not hit:
                break
            self._partial_close(fraction)
            self._tp_stage += 1

    def _partial_close(self, fraction: float) -> None:
        assert self.instrument is not None
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        qty = positions[0].quantity
        reduce_qty = self.instrument.make_qty(abs(float(qty)) * fraction, round_down=True)
        if float(reduce_qty) <= 0.0:
            return
        side = OrderSide.SELL if qty.is_positive() else OrderSide.BUY
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=reduce_qty,
                reduce_only=True,
            ),
        )

    def _reset_trade_state(self) -> None:
        self._tp_stage = 0

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._reset_trade_state()
        self._enter(side, price)

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= entry * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= entry * (100.0 + pct)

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
        self.rsi.reset()
        self.atr.reset()
        self._weekly_close = None
        self._week_key = None
        self._prev_rsi = None
        self._last_open_long = None
        self._last_open_short = None
        self._prev_last_open_long = None
        self._prev_last_open_short = None
        self._up_trend = self._down_trend = 0.0
        self._trend = 1
        self._prev_up_trend = self._prev_down_trend = 0.0
        self._prev_st_line = None
        self._prev_close = None
        self._tp_stage = 0
        self._exit_pending = False
        self._deferred_entry = None
