from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "doji-sma-confirm-bracket-flip"


class DojiSmaConfirmBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    doji_threshold: PositiveFloat = 0.3
    sma_period: PositiveInt = 40
    risk_reward_ratio: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 0.5
    warmup_days: PositiveInt = 40
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.34


class DojiSmaConfirmBracketFlip(Strategy):
    """Doji with SMA trend confirmation and risk-reward brackets.

    FMZ index 3721 (增强型十字星烛台趋势反转量化交易策略-Enhanced-Doji-Candlestick-Trend-Reversal-Quantitative-Trading-Strategy.md).
    On doji bars, long when bullish confirm (green candle, tight lower wick) on current or
    prior bar; short on bearish confirm. Brackets use ``stop_loss_pct`` with
    ``risk_reward_ratio`` take-profit; any later doji closes all legs. Source ``period: 2d``
    → ``1-DAY-LAST-EXTERNAL`` (Binance no 2d); ``sma_period`` 40 keeps Pine 20×2d lookback.
    Pine ``stopLossPips * mintick`` converted to ``stop_loss_pct`` 0.5.

    Opening orders are sized only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot. The strategy never opens while any position or
    order is live: a doji or bracket breach closes reduce-only and latches (cancel open
    orders, keep closing) until the account is actually flat with no pending orders; a
    position without known brackets (restart/external) is closed the same way.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, exposure snapshot, exit latch.
    Changelog 2026-08-17: review — sma_period 40 after 2d→1d remap (Pine 20 on 2d bars).
    Changelog 2026-08-17: initial port.
    """

    def __init__(self, config: DojiSmaConfirmBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.01 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.01 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sma = SimpleMovingAverage(int(config.sma_period))
        self._prev_bullish_confirm = False
        self._prev_bearish_confirm = False
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        bracket_hit = in_position and self._bracket_hit(high, low, is_long=is_long)

        # Always advance the SMA and confirm-candle state, even while exiting.
        signals = self._advance(bar, trade=True)
        reversal_doji = signals is not None and signals[3]

        if self._exit_pending or bracket_hit or (in_position and reversal_doji):
            if self._latch_exit(in_position):
                return
        if in_position or self._has_pending() or signals is None:
            # Never add or flip while a position or any order is still live.
            return

        _, long_sig, short_sig, _ = signals
        if long_sig:
            self._enter(OrderSide.BUY, close)
        elif short_sig:
            self._enter(OrderSide.SELL, close)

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
        self._clear_brackets()
        return False

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, bool, bool] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        self._sma.update_raw(close)
        if not self._sma.initialized:
            return None

        is_doji = self._is_doji(open_, high, low, close, float(self.config.doji_threshold))
        bullish_confirm = close > open_ and low >= open_ * 0.99
        bearish_confirm = close < open_ and high <= open_ * 1.01

        long_sig = short_sig = False
        if trade and is_doji:
            long_sig = bullish_confirm or self._prev_bullish_confirm
            short_sig = bearish_confirm or self._prev_bearish_confirm

        reversal_doji = is_doji if trade else False
        self._prev_bullish_confirm = bullish_confirm
        self._prev_bearish_confirm = bearish_confirm
        if not trade:
            return None
        return is_doji, long_sig, short_sig, reversal_doji

    @staticmethod
    def _is_doji(open_: float, high: float, low: float, close: float, threshold: float = 0.3) -> bool:
        span = high - low
        if span <= 0.0:
            return True
        return abs(close - open_) <= span * threshold

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            # Position without known brackets (restart/external): exit rather than hold unprotected.
            return True
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        risk = price * float(self.config.stop_loss_pct) / 100.0
        reward = risk * float(self.config.risk_reward_ratio)
        direction = 1.0 if side == OrderSide.BUY else -1.0
        self._stop_price = price - direction * risk
        self._take_profit_price = price + direction * reward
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._sma.reset()
        self._prev_bullish_confirm = False
        self._prev_bearish_confirm = False
        self._clear_brackets()
