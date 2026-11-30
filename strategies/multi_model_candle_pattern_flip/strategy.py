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
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "multi-model-candle-pattern-flip"


def candle_model_signals(
    *,
    bar_dir: int,
    prev_bar_dir: int,
    body: float,
    avg_body: float,
    min_px: float,
    max_px: float,
    prev_min: float,
    prev_max: float,
    low: float,
    high: float,
    prev_low: float,
    prev_high: float,
    use_engulfing: bool,
    use_harami: bool,
    use_harami_cross: bool,
) -> tuple[bool, bool]:
    """Return bullish/bearish Noro candle-model entries for one completed bar."""

    doji = body < avg_body / 10.0
    up_eng = (
        use_engulfing
        and bar_dir == 1
        and prev_bar_dir == -1
        and min_px <= prev_min
        and max_px >= prev_max
    )
    dn_eng = (
        use_engulfing
        and bar_dir == -1
        and prev_bar_dir == 1
        and min_px <= prev_min
        and max_px >= prev_max
    )
    up_har = (
        use_harami
        and bar_dir == 1
        and prev_bar_dir == -1
        and min_px >= prev_min
        and max_px <= prev_max
    )
    dn_har = (
        use_harami
        and bar_dir == -1
        and prev_bar_dir == 1
        and min_px >= prev_min
        and max_px <= prev_max
    )
    up_harc = (
        use_harami_cross
        and doji
        and prev_bar_dir == -1
        and low >= prev_min
        and high <= prev_max
    )
    dn_harc = (
        use_harami_cross
        and doji
        and prev_bar_dir == 1
        and low >= prev_min
        and high <= prev_max
    )
    return (up_eng or up_har or up_harc), (dn_eng or dn_har or dn_harc)


class MultiModelCandlePatternFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    use_engulfing: bool = True
    use_harami: bool = True
    use_harami_cross: bool = True
    allow_long: bool = True
    allow_short: bool = True
    reversive_trading: bool = False
    body_sma_period: PositiveInt = 10
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.39


class MultiModelCandlePatternFlip(Strategy):
    """Noro engulfing/harami/harami-cross long-short flip.

    FMZ index 4114 (Multi-model-Candlestick-Pattern-Combination-Strategy.md).
    Pine ``strategy.entry`` long on ``up1|up2|up3``, short on ``dn1|dn2|dn3``;
    flatten opposite side first. When ``rev`` is false, exit all on same-color
    large-body bar. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). An opposite signal closes reduce-only first
    and opens only in ``on_position_closed`` once flat with nothing pending. The source
    has no loss exit, so ``stop_loss_pct`` closes when a completed bar breaches that
    distance from the actual average entry (also after a restart); a net position without
    a strategy position record is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: MultiModelCandlePatternFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._body_sma = SimpleMovingAverage(int(config.body_sma_period))
        self._prev_bar_dir: int | None = None
        self._prev_min: float | None = None
        self._prev_max: float | None = None
        self._prev_low: float | None = None
        self._prev_high: float | None = None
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
            self._advance(bar=data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar=bar, trade=True)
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
        buy_sig, sell_sig, exit_all = signals
        if exit_all and (is_long or is_short):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        long_sig, short_sig = buy_sig, sell_sig
        close = bar.close.as_double()
        if long_sig and not is_long and self.config.allow_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif short_sig and not is_short and self.config.allow_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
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

    def _advance(self, *, bar: Bar, trade: bool) -> tuple[bool, bool, bool] | None:
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        body = abs(close - open_px)
        self._body_sma.update_raw(body)
        if not self._body_sma.initialized:
            self._store_prev(open_px, high, low, close)
            return None

        avg_body = float(self._body_sma.value)
        min_px = min(close, open_px)
        max_px = max(close, open_px)
        if close > open_px:
            bar_dir = 1
        elif close < open_px:
            bar_dir = -1
        else:
            bar_dir = 0

        buy_sig = sell_sig = False
        exit_all = False
        if (
            self._prev_bar_dir is not None
            and self._prev_min is not None
            and self._prev_max is not None
            and self._prev_low is not None
            and self._prev_high is not None
        ):
            buy_sig, sell_sig = candle_model_signals(
                bar_dir=bar_dir,
                prev_bar_dir=self._prev_bar_dir,
                body=body,
                avg_body=avg_body,
                min_px=min_px,
                max_px=max_px,
                prev_min=self._prev_min,
                prev_max=self._prev_max,
                low=low,
                high=high,
                prev_low=self._prev_low,
                prev_high=self._prev_high,
                use_engulfing=self.config.use_engulfing,
                use_harami=self.config.use_harami,
                use_harami_cross=self.config.use_harami_cross,
            )
            if not self.config.reversive_trading:
                is_long = self.portfolio.is_net_long(self.config.instrument_id)
                is_short = self.portfolio.is_net_short(self.config.instrument_id)
                same_dir = (is_long and bar_dir == 1) or (is_short and bar_dir == -1)
                exit_all = same_dir and body > avg_body / 2.0

        self._store_prev(open_px, high, low, close, bar_dir)
        if not trade:
            return None
        return buy_sig, sell_sig, exit_all

    def _store_prev(
        self,
        open_px: float,
        high: float,
        low: float,
        close: float,
        bar_dir: int | None = None,
    ) -> None:
        if bar_dir is None:
            if close > open_px:
                bar_dir = 1
            elif close < open_px:
                bar_dir = -1
            else:
                bar_dir = 0
        self._prev_bar_dir = bar_dir
        self._prev_min = min(close, open_px)
        self._prev_max = max(close, open_px)
        self._prev_low = low
        self._prev_high = high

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
        self._prev_bar_dir = None
        self._prev_min = None
        self._prev_max = None
        self._prev_low = None
        self._prev_high = None
        self._exit_pending = False
        self._deferred_entry = None
