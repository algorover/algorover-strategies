from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex, SimpleMovingAverage, Stochastics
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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "stoch-slow-sma200-rsi-bracket"


class StochSlowSma200RsiBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stoch_length: PositiveInt = 30
    smooth_k: PositiveInt = 18
    smooth_d: PositiveInt = 7
    overbought: PositiveFloat = 40.0
    oversold: PositiveFloat = 19.0
    min_k_value: PositiveFloat = 12.0
    sma_length: PositiveInt = 200
    rsi_length: PositiveInt = 14
    take_profit_pct: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 0.4
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class StochSlowSma200RsiBracket(Strategy):
    """Slow stochastic crosses with SMA200 trend filter and RSI gate.

    FMZ index 3691 (KRK-ADA-1H-Stochastic-Slow-Strategy-with-More-Entries-and-AI.md).
    Entries on K/D cross in OB/OS zones, plus price/SMA200 cross with zone + RSI gate
    (Pine RNN stub ``rsi > 50 ? 1 : -1``). Bracket exits replace Pine ``close*500/200``
    bug with percent SL/TP (~500/200 points at typical BTC prices). Source ``period: 1h``.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and exposure gate; the bracket
    stop runs through an exit latch that cancels open orders and closes reduce-only until flat,
    and is rebuilt from the actual average entry when bracket state is missing (restart);
    reversals close reduce-only first and open only once flat with nothing pending.
    """

    def __init__(self, config: StochSlowSma200RsiBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_bar_type = config.bar_type
        self._stoch = Stochastics(
            int(config.stoch_length),
            int(config.smooth_d),
            int(config.smooth_k),
            ma_type=MovingAverageType.SIMPLE,
            d_method="moving_average",
        )
        self._sma = SimpleMovingAverage(int(config.sma_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length))
        self._prev_k: float | None = None
        self._prev_d: float | None = None
        self._prev_close: float | None = None
        self._prev_sma: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        # A reversal that could not open before the next bar is stale; the new bar decides.
        self._deferred_entry = None
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        long_sig, short_sig = self._advance(bar, trade=True)
        if self._risk_exit(bar):
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        closing = False
        if (is_long or is_short) and self._take_profit_hit(high, low, is_long=is_long):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            closing = True
            is_long = is_short = False
            self._stop_price = self._take_profit_price = 0.0

        if self._has_pending() or (not long_sig and not short_sig):
            return

        # Close any opposite position reduce-only first; the new side opens only once flat.
        if long_sig and not is_long:
            self._reverse_to(OrderSide.BUY, close, closing=closing)
        elif short_sig and not is_short:
            self._reverse_to(OrderSide.SELL, close, closing=closing)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        if self._stoch.initialized:
            self._prev_k, self._prev_d = self._stoch.value_k, self._stoch.value_d
        self._stoch.update_raw(
            bar.high.as_double(),
            bar.low.as_double(),
            close,
        )
        self._sma.update_raw(close)
        self._rsi.update_raw(close)

        long_sig = short_sig = False
        if (
            trade
            and self._stoch.initialized
            and self._sma.initialized
            and self._rsi.initialized
            and self._prev_k is not None
            and self._prev_d is not None
            and self._prev_close is not None
            and self._prev_sma is not None
        ):
            k = self._stoch.value_k
            d = self._stoch.value_d
            cross_up = self._prev_k <= self._prev_d and k > d
            cross_dn = self._prev_k >= self._prev_d and k < d
            ai = 1 if self._rsi.value > 50.0 else -1
            zone_long = k < float(self.config.oversold) and k > float(self.config.min_k_value)
            zone_short = k > float(self.config.overbought) and k > float(self.config.min_k_value)
            price_cross_up = self._prev_close <= self._prev_sma and close > self._sma.value
            price_cross_dn = self._prev_close >= self._prev_sma and close < self._sma.value
            long_sig = (cross_up and zone_long) or (
                price_cross_up and zone_long and ai == 1
            )
            short_sig = (cross_dn and zone_short) or (
                price_cross_dn and zone_short and ai == -1
            )

        if self._sma.initialized:
            self._prev_close = close
            self._prev_sma = float(self._sma.value)
        return long_sig, short_sig

    def _set_brackets(self, side: OrderSide, price: float) -> None:
        sl = float(self.config.stop_loss_pct) / 100.0
        tp = float(self.config.take_profit_pct) / 100.0
        if side == OrderSide.BUY:
            self._stop_price = price * (1.0 - sl)
            self._take_profit_price = price * (1.0 + tp)
        else:
            self._stop_price = price * (1.0 + sl)
            self._take_profit_price = price * (1.0 - tp)

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Bracket stop on a completed bar; rebuilt from the average entry when state is missing."""
        entry = self._average_entry()
        if entry is None or entry <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            self._set_brackets(OrderSide.BUY if is_long else OrderSide.SELL, entry)
        if is_long:
            return low <= self._stop_price
        return high >= self._stop_price

    def _take_profit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        if self._take_profit_price <= 0.0:
            return False
        if is_long:
            return high >= self._take_profit_price
        return low <= self._take_profit_price

    def _is_in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )

    def _risk_exit(self, bar: Bar) -> bool:
        """Run the percent stop and exit latch; True while the exit is still in progress."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(bar.high.as_double(), bar.low.as_double(), is_long=is_long)
        if self._exit_pending or stop_hit:
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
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

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _reverse_to(self, side: OrderSide, price: float, *, closing: bool = False) -> None:
        """Open from flat, or close the opposite position first and open once flat."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if not closing and (
            (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short)
        ):
            return
        if is_long or is_short:
            # Close reduce-only first; the new side opens only once flat with nothing pending.
            self._deferred_entry = (side, price)
            if not closing:
                self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        self._try_deferred_entry()

    def on_order_canceled(self, event) -> None:
        self._try_deferred_entry()

    def _try_deferred_entry(self) -> None:
        deferred = self._deferred_entry
        if deferred is None or self._exit_pending:
            return
        if self._is_in_position() or self._has_pending():
            return
        self._deferred_entry = None
        side, price = deferred
        self._enter(side, price)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float):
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

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        # Bracket levels are anchored to the signal close of the submitted entry.
        self._set_brackets(side, price)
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
        self._exit_pending = False
        self._deferred_entry = None
        self._stoch.reset()
        self._sma.reset()
        self._rsi.reset()
        self._prev_k = None
        self._prev_d = None
        self._prev_close = None
        self._prev_sma = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
