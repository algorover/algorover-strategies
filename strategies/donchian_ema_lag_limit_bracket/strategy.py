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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "donchian-ema-lag-limit-bracket"


class DonchianEmaLagLimitBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    channel_length: PositiveInt = 24
    ema_length: PositiveInt = 200
    take_profit_ratio: PositiveFloat = 3.0
    stop_lookback: PositiveInt = 3
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0186
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.023


class DonchianEmaLagLimitBracket(Strategy):
    """Lagged Donchian channel + EMA filter with limit entry bracket.

    FMZ index 5190 (缓慢均线策略Slow-Moving-Average-Strategy.md). Executable Pine:
    ``bear/bull`` setup on prior close vs lagged Donchian rails and EMA filter;
    ``Bear/Bull`` confirm with lower-low / higher-high; limit entry at ``close[1]``
    with ``highest(3)`` / ``lowest(3)`` stop and ``ratio`` take-profit; cancel on
    stop breach or half-way to TP; close on opposite setup. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``.

    The limit entry and bracket are strategy-side intents evaluated on completed
    bars, not venue orders: a later bar whose range reaches the limit submits a
    market entry, and stop/take-profit breaches close at market.

    Managed runtime contract: one netting position, entered only when flat with
    no pending orders and sized by the shared capital-fraction decision against
    the Runtime exposure snapshot at the limit price. Pine ``qty=1`` (1 ETH)
    becomes ``order_fraction``; the port's ``use_fixed_qty`` (instrument minimum
    quantity) and unused ``notional_fraction`` modes are removed. Bracket,
    unknown-bracket and opposite-setup exits cancel open orders and close
    reduce-only through a latch that repeats until actually flat with no
    pending orders; the pending limit intent cannot fill on that path.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing (fixed quantity
    replaced by order_fraction), exit latch.
    """

    def __init__(self, config: DonchianEmaLagLimitBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        lb = int(config.channel_length)
        stop_lb = int(config.stop_lookback)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(config.ema_length)
        self._highs: deque[float] = deque(maxlen=lb + 2)
        self._lows: deque[float] = deque(maxlen=lb + 2)
        self._channel_high_hist: deque[float] = deque(maxlen=3)
        self._channel_low_hist: deque[float] = deque(maxlen=3)
        self._stop_highs: deque[float] = deque(maxlen=stop_lb)
        self._stop_lows: deque[float] = deque(maxlen=stop_lb)
        self._prev_close: float | None = None
        self._prev_low: float | None = None
        self._prev_high: float | None = None
        self._prev_bear = False
        self._prev_bull = False
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._pending_side: OrderSide | None = None
        self._pending_limit = 0.0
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
            self._advance(bar=data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        state = self._advance(bar=bar, trade=True)
        if state is None:
            return
        if self._exit_pending and self._latch_exit():
            return
        if self._has_pending():
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if self._pending_side is not None and not is_long and not is_short:
            if self._pending_side == OrderSide.SELL:
                cancel = high > state["sl_short"] or low < state["short_cancel_mid"]
                fill = high >= self._pending_limit
            else:
                cancel = low < state["sl_long"] or high > state["long_cancel_mid"]
                fill = low <= self._pending_limit
            if cancel:
                self._pending_side = None
                self._pending_limit = 0.0
            elif fill:
                if self._pending_side == OrderSide.SELL:
                    self._stop_price = state["sl_short"]
                    self._take_profit_price = state["tp_short"]
                else:
                    self._stop_price = state["sl_long"]
                    self._take_profit_price = state["tp_long"]
                self._enter(self._pending_side, self._pending_limit)
                self._pending_side = None
                self._pending_limit = 0.0
                is_long = self.portfolio.is_net_long(self.config.instrument_id)
                is_short = self.portfolio.is_net_short(self.config.instrument_id)

        # No known bracket (restart or external position): exit rather than hold unprotected.
        unknown_bracket = self._stop_price <= 0.0
        if is_short:
            if (
                unknown_bracket
                or high >= self._stop_price
                or low <= self._take_profit_price
                or state["bull"]
            ):
                self._exit()
                is_short = False

        if is_long:
            if (
                unknown_bracket
                or low <= self._stop_price
                or high >= self._take_profit_price
                or state["bear"]
            ):
                self._exit()
                is_long = False

        if not is_long and not is_short and self._pending_side is None:
            if state["bear_signal"]:
                self._pending_side = OrderSide.SELL
                self._pending_limit = state["bid_short"]
            elif state["bull_signal"]:
                self._pending_side = OrderSide.BUY
                self._pending_limit = state["bid_long"]

    def _advance(self, *, bar: Bar, trade: bool) -> dict[str, float | bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        self._ema.update_raw(close)
        self._highs.append(high)
        self._lows.append(low)
        self._stop_highs.append(high)
        self._stop_lows.append(low)

        lb = int(self.config.channel_length)
        if len(self._highs) < lb + 1 or not self._ema.initialized:
            if trade:
                self._stash_bar(close, low, high, False, False)
            return None

        channel_high = max(list(self._highs)[-(lb + 1) : -1])
        channel_low = min(list(self._lows)[-(lb + 1) : -1])
        self._channel_high_hist.append(channel_high)
        self._channel_low_hist.append(channel_low)

        if len(self._channel_high_hist) < 2 or self._prev_close is None:
            if trade:
                self._stash_bar(close, low, high, False, False)
            return None

        prev_channel_high = self._channel_high_hist[-2]
        prev_channel_low = self._channel_low_hist[-2]
        ema = self._ema.value
        bear = (
            self._prev_close > prev_channel_high
            and close < open_
            and high > ema
        )
        bull = (
            self._prev_close < prev_channel_low
            and open_ < close
            and low < ema
        )
        bear_signal = self._prev_bear and self._prev_low is not None and low < self._prev_low
        bull_signal = self._prev_bull and self._prev_high is not None and high > self._prev_high

        sl_short = max(self._stop_highs) if self._stop_highs else high
        sl_long = min(self._stop_lows) if self._stop_lows else low
        bid_short = self._prev_close
        bid_long = self._prev_close
        ratio = float(self.config.take_profit_ratio)
        tp_short = bid_short - ((sl_short - bid_short) * ratio)
        tp_long = bid_long + ((bid_long - sl_long) * ratio)

        if trade:
            self._stash_bar(close, low, high, bear, bull)

        return {
            "bear": bear,
            "bull": bull,
            "bear_signal": bear_signal,
            "bull_signal": bull_signal,
            "bid_short": bid_short,
            "bid_long": bid_long,
            "sl_short": sl_short,
            "sl_long": sl_long,
            "tp_short": tp_short,
            "tp_long": tp_long,
            "short_cancel_mid": (bid_short + tp_short) / 2.0,
            "long_cancel_mid": (bid_long + tp_long) / 2.0,
        }

    def _stash_bar(
        self,
        close: float,
        low: float,
        high: float,
        bear: bool,
        bull: bool,
    ) -> None:
        self._prev_close = close
        self._prev_low = low
        self._prev_high = high
        self._prev_bear = bear
        self._prev_bull = bull

    def _exit(self) -> None:
        """Close reduce-only through the exit latch and forget the bracket."""
        self._latch_exit()
        self._stop_price = self._take_profit_price = 0.0

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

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
        """Size an opening from the Runtime snapshot; never assume zero exposure."""
        instrument = self.instrument
        assert instrument is not None
        config = self.config
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [config.instrument_id], fallback_price=price,
            )
            decision = capital_fraction_decision(
                initial_capital=config.initial_capital,
                leverage=config.leverage,
                order_fraction=config.order_fraction,
                max_total_exposure_fraction=config.max_total_exposure_fraction,
                max_equivalent_leverage=config.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(instrument.multiplier),
                min_quantity=(
                    float(instrument.min_quantity) if instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(instrument.min_notional) if instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(config.instrument_id),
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._ema.reset()
        self._highs.clear()
        self._lows.clear()
        self._channel_high_hist.clear()
        self._channel_low_hist.clear()
        self._stop_highs.clear()
        self._stop_lows.clear()
        self._prev_close = None
        self._prev_low = None
        self._prev_high = None
        self._prev_bear = False
        self._prev_bull = False
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._pending_side = None
        self._pending_limit = 0.0
