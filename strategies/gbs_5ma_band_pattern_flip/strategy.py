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
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "gbs-5ma-band-pattern-flip"


class Gbs5maBandPatternFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    band_length: PositiveInt = 5
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Gbs5maBandPatternFlip(Strategy):
    """GBS candle pattern entries with 5-MA high/low band exits.

    FMZ index 5801 (黄金抛物线突破策略Golden-Parabola-Breakout-Strategy.md).
    Long on ``gbsBuyCondition`` (bullish impulse under ``avgHigh``); short on
    ``gbsSellCondition`` above ``avgLow``. Close long when ``close < avgLow`` or
    ``low < avgLow``; close short when ``close > avgHigh`` or ``high > avgHigh``.
    Source ``period: 4h`` → ``4-HOUR-LAST-EXTERNAL``.
    2026-08-21 review: allow band exits when entry orders are pending.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. A reversal (or an exit followed by an entry on the same bar)
    closes the open position reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders; it never opens
    while the opposite position is live. The added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a completed bar breaches the percentage from the actual average
    entry price (read from the cache every bar, so it also covers a restart), then latches
    (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: Gbs5maBandPatternFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._avg_high = SimpleMovingAverage(int(config.band_length))
        self._avg_low = SimpleMovingAverage(int(config.band_length))
        self._opens: deque[float] = deque(maxlen=4)
        self._closes: deque[float] = deque(maxlen=4)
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

        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        buy_sig, sell_sig, exit_long, exit_short, ready = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        stop_hit = (is_long or is_short) and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit():
                return
            is_long = is_short = False
        if not ready:
            return

        close = bar.close.as_double()
        exit_now = (is_long and exit_long) or (is_short and exit_short)
        is_long = is_long and not exit_long
        is_short = is_short and not exit_short

        side: OrderSide | None = None
        if not self._has_pending():
            if buy_sig and not is_long:
                side = OrderSide.BUY
            elif sell_sig and not is_short:
                side = OrderSide.SELL
        if exit_now or (side is not None and (is_long or is_short)):
            # Band exits run even with pending entries; any entry opens only after flat.
            self._deferred_entry = (side, close) if side is not None else None
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if side is not None:
            self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    @staticmethod
    def _body(open_: float, close: float) -> float:
        return close - open_

    def _gbs_buy(
        self,
        *,
        open_: float,
        high: float,
        low: float,
        close: float,
        avg_high: float,
    ) -> bool:
        if len(self._opens) < 3 or len(self._closes) < 3:
            return False
        body = close - open_
        if body <= 0.0:
            return False
        o1, o2, o3 = self._opens[-1], self._opens[-2], self._opens[-3]
        c1, c2, c3 = self._closes[-1], self._closes[-2], self._closes[-3]
        return (
            high - close < body
            and open_ - low < body
            and body > c1 - o1
            and body > c2 - o2
            and body > c3 - o3
            and c1 < avg_high
            and c2 < avg_high
            and c3 < avg_high
            and o1 < avg_high
            and o2 < avg_high
            and o3 < avg_high
        )

    def _gbs_sell(
        self,
        *,
        open_: float,
        high: float,
        low: float,
        close: float,
        avg_low: float,
    ) -> bool:
        if len(self._opens) < 3 or len(self._closes) < 3:
            return False
        body = open_ - close
        if body <= 0.0:
            return False
        o1, o2, o3 = self._opens[-1], self._opens[-2], self._opens[-3]
        c1, c2, c3 = self._closes[-1], self._closes[-2], self._closes[-3]
        return (
            body > o1 - c1
            and body > o2 - c2
            and body > o3 - c3
            and o1 > avg_low
            and o2 > avg_low
            and o3 > avg_low
            and body > open_ - low
            and body > high - open_
        )

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, bool, bool, bool]:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        self._avg_high.update_raw(high)
        self._avg_low.update_raw(low)

        buy_sig = sell_sig = exit_long = exit_short = False
        ready = self._avg_high.initialized and self._avg_low.initialized
        if ready:
            avg_high = float(self._avg_high.value)
            avg_low = float(self._avg_low.value)
            if trade:
                buy_sig = self._gbs_buy(
                    open_=open_,
                    high=high,
                    low=low,
                    close=close,
                    avg_high=avg_high,
                )
                sell_sig = self._gbs_sell(
                    open_=open_,
                    high=high,
                    low=low,
                    close=close,
                    avg_low=avg_low,
                )
                exit_long = close < avg_low or low < avg_low
                exit_short = close > avg_high or high > avg_high

        self._opens.append(open_)
        self._closes.append(close)
        return buy_sig, sell_sig, exit_long, exit_short, ready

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Completed-bar loss exit from the actual average entry price (restart safe)."""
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

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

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
        self._exit_pending = False
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._avg_high.reset()
        self._avg_low.reset()
        self._opens.clear()
        self._closes.clear()
