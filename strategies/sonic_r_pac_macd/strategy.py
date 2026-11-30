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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sonic-r-pac-macd"


class SonicRPacMacdConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    hilo_length: PositiveInt = 34
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    macd_length: PositiveInt = 9
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SonicRPacMacd(Strategy):
    """Sonic R price action channel with bar-color MACD entries.

    FMZ index 3031 (基于价格通道和MACD的多时间框架交易策略Price-Channel-and-MACD-Based-Multi-Timeframe-Trading-Strategy.md).
    EMA high/low PAC channel plus MACD histogram state machine ``hisup``/``hisdown``,
    ``conbuy``/``consell`` arming, and ``gobuy``/``gosell`` candle filters.
    Pine ``useTPandSL`` defaults false — no bracket exits ported.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Changelog 2026-08-13: ``hisup[5]`` / ``hisdown[5]`` / ``MACD[5]`` use 5-bar
    lookback (``history[-5]``), not 6.

    Managed runtime (Strategy Refactor V3): opening orders go only through the shared
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). An opposite signal closes the open position
    reduce-only first and defers the new entry until ``on_position_closed`` proves the
    account flat with no pending orders. The added ``stop_loss_pct`` loss exit (not in
    the source) closes reduce-only when a completed bar breaches the percentage from the
    actual average entry price, then latches until flat with nothing pending.
    """

    def __init__(self, config: SonicRPacMacdConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        hl = int(config.hilo_length)
        self._pac_low = ExponentialMovingAverage(hl)
        self._pac_high = ExponentialMovingAverage(hl)
        self._macd_fast = ExponentialMovingAverage(int(config.fast_length))
        self._macd_slow = ExponentialMovingAverage(int(config.slow_length))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_length))
        self._hisup = 0
        self._hisdown = 0
        self._conbuy = 0
        self._consell = 0
        self._prev_delta: float | None = None
        self._hisup_history: deque[int] = deque(maxlen=6)
        self._hisdown_history: deque[int] = deque(maxlen=6)
        self._macd_history: deque[float] = deque(maxlen=6)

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        gobuy, gosell = self._advance(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending() or (not gobuy and not gosell):
            return

        close = bar.close.as_double()
        if gobuy and not is_long:
            side = OrderSide.BUY
        elif gosell and not gobuy and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _advance(self, bar: Bar) -> tuple[bool, bool]:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        hisup_5 = self._hisup_history[-5] if len(self._hisup_history) >= 5 else None
        macd_5 = self._macd_history[-5] if len(self._macd_history) >= 5 else None
        hisdown_5 = self._hisdown_history[-5] if len(self._hisdown_history) >= 5 else None

        self._pac_low.update_raw(low)
        self._pac_high.update_raw(high)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)

        gobuy = gosell = False
        if not (
            self._pac_low.initialized
            and self._pac_high.initialized
            and self._macd_fast.initialized
            and self._macd_slow.initialized
        ):
            return gobuy, gosell

        pac_l = float(self._pac_low.value)
        pac_h = float(self._pac_high.value)
        channel = pac_h - pac_l
        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)

        if not self._macd_signal.initialized:
            return gobuy, gosell

        delta = macd_line - float(self._macd_signal.value)
        prev_delta = self._prev_delta

        if prev_delta is not None:
            if delta > prev_delta and delta > 0.0:
                self._hisup = 1
            elif delta < prev_delta:
                self._hisup = -1
            if delta < prev_delta and delta < 0.0:
                self._hisdown = 1
            elif delta > prev_delta:
                self._hisdown = -1

        if prev_delta is not None:
            if self._hisdown == 1 or macd_line < 0.0:
                self._conbuy = 1
            elif hisup_5 == 1 and macd_5 is not None and macd_5 > 0.0:
                self._conbuy = -1

            if self._hisup == 1 or macd_line > 0.0:
                self._consell = 1
            elif hisdown_5 == 1 and macd_5 is not None and macd_5 < 0.0:
                self._consell = -1

            if channel > 0.0:
                body_up = close - open_
                body_down = open_ - close
                upper_wick = high - close
                lower_wick = close - low

                gobuy = (
                    self._conbuy == 1
                    and body_up < 2.0 * channel
                    and upper_wick < channel / 2.0
                    and self._hisup == 1
                    and macd_line > 0.0
                    and close - pac_h < 1.5 * channel
                    and close > open_
                    and upper_wick < body_up
                    and close > pac_h
                )
                gosell = (
                    self._consell == 1
                    and body_down < 2.0 * channel
                    and lower_wick < channel / 2.0
                    and self._hisdown == 1
                    and macd_line < 0.0
                    and pac_l - close < 1.5 * channel
                    and close < open_
                    and lower_wick < body_down
                    and close < pac_l
                )

        self._hisup_history.append(self._hisup)
        self._hisdown_history.append(self._hisdown)
        self._macd_history.append(macd_line)
        self._prev_delta = delta
        return gobuy, gosell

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._pac_low.reset()
        self._pac_high.reset()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._hisup = 0
        self._hisdown = 0
        self._conbuy = 0
        self._consell = 0
        self._prev_delta = None
        self._hisup_history.clear()
        self._hisdown_history.clear()
        self._macd_history.clear()
        self._exit_pending = False
        self._deferred_entry = None
