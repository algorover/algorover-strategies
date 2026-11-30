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
from nautilus_trader.indicators import MovingAverageType, Stochastics
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "mtf-stoch-hhll-bracket"


class MtfStochHhllBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    period_k: PositiveInt = 15
    period_d: PositiveInt = 5
    slowing: PositiveInt = 4
    overbought: PositiveFloat = 85.0
    oversold: PositiveFloat = 15.0
    pattern_length: PositiveInt = 5
    stop_loss_pct: PositiveFloat = 3.7
    take_profit_pct: PositiveFloat = 1.8
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfStochHhllBracket(Strategy):
    """15m stochastic cross with higher-low / lower-high pattern and percent brackets.

    FMZ index 4017 — Multi-Timeframe-Stochastic-Oscillator-Strategy-with-Trend-Confirmation-Trading-System.md.
    Executable Pine: main ``15`` minute stochastic K/D cross in extreme zones plus five-bar higher-low
    or lower-high confirmation; 30m/60m stochastics are computed but not gated in entry booleans.
    Brackets use ``3.7%`` stop and ``1.8%`` take-profit from entry close. Source ``period: 1h`` with
    ``tf_main=15`` → ``15-MINUTE-LAST-EXTERNAL``.
    2026-08-18 review: higher-low / lower-high compare against the five bars before the current bar
    (``ta.lowest(low[1], 5)``), not including the current bar.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). An opposite signal closes reduce-only first
    and opens only in ``on_position_closed`` once flat with nothing pending; brackets are
    set only for a submitted entry. After a restart without bracket state they are
    rebuilt from the actual average entry; a net position without a strategy position
    record is closed. Bracket exits latch until flat with nothing pending.
    """

    def __init__(self, config: MtfStochHhllBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.take_profit_pct >= 100.0:
            raise ValueError("take_profit_pct must be below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        pl = int(config.pattern_length)
        self._highs: deque[float] = deque(maxlen=pl + 1)
        self._lows: deque[float] = deque(maxlen=pl + 1)
        self._stoch = Stochastics(
            int(config.period_k),
            int(config.period_d),
            int(config.slowing),
            ma_type=MovingAverageType.SIMPLE,
            d_method="moving_average",
        )
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )

        long_signal, short_signal = self._advance(bar, trade=True)
        if self._exit_pending or risk_hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return

        if long_signal and self.config.allow_long and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._open(OrderSide.BUY, close)
        elif short_signal and self.config.allow_short and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._open(OrderSide.SELL, close)

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            # Restart without bracket state: rebuild the percent brackets from the actual entry.
            entry = float(positions[0].avg_px_open)
            if entry <= 0.0:
                return True
            self._set_brackets(long=is_long, entry=entry)
        return self._bracket_hit(long=is_long, high=high, low=low)

    def _set_brackets(self, *, long: bool, entry: float) -> None:
        stop_ratio = float(self.config.stop_loss_pct) / 100.0
        target_ratio = float(self.config.take_profit_pct) / 100.0
        if long:
            self._stop_price = entry * (1.0 - stop_ratio)
            self._take_profit_price = entry * (1.0 + target_ratio)
        else:
            self._stop_price = entry * (1.0 + stop_ratio)
            self._take_profit_price = entry * (1.0 - target_ratio)

    def _open(self, side: OrderSide, close: float) -> None:
        if self._enter(side, close):
            self._set_brackets(long=side == OrderSide.BUY, entry=close)

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_brackets()
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_k = self._stoch.value_k if self._stoch.initialized else None
        prev_d = self._stoch.value_d if self._stoch.initialized else None
        self._stoch.update_raw(high, low, close)
        self._highs.append(high)
        self._lows.append(low)

        long_signal = short_signal = False
        pl = int(self.config.pattern_length)
        if (
            trade
            and prev_k is not None
            and prev_d is not None
            and self._stoch.initialized
            and len(self._lows) > pl
            and len(self._highs) > pl
        ):
            k = self._stoch.value_k
            d = self._stoch.value_d
            confirm_buy = prev_k <= prev_d and k > d and k < float(self.config.oversold)
            prior_lows = list(self._lows)[:-1]
            higher_low = low > min(prior_lows)
            confirm_sell = prev_k >= prev_d and k < d and k > float(self.config.overbought)
            prior_highs = list(self._highs)[:-1]
            lower_high = high < max(prior_highs)
            long_signal = confirm_buy and higher_low
            short_signal = confirm_sell and lower_high
        return long_signal, short_signal

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 and self._take_profit_price <= 0.0:
            return False
        if long:
            stop_hit = self._stop_price > 0.0 and low <= self._stop_price
            tp_hit = self._take_profit_price > 0.0 and high >= self._take_profit_price
        else:
            stop_hit = self._stop_price > 0.0 and high >= self._stop_price
            tp_hit = self._take_profit_price > 0.0 and low <= self._take_profit_price
        return stop_hit or tp_hit

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        self._highs.clear()
        self._lows.clear()
        self._stoch.reset()
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
