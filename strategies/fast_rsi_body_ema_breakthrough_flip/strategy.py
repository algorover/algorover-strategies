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
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "fast-rsi-body-ema-breakthrough-flip"


class _Rma:
    def __init__(self, period: int) -> None:
        self._period = period
        self._seed: list[float] = []
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, sample: float) -> float | None:
        if self.value is None:
            self._seed.append(sample)
            if len(self._seed) < self._period:
                return None
            self.value = sum(self._seed) / self._period
            return self.value
        self.value = (self.value * (self._period - 1) + sample) / self._period
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class FastRsiBodyEmaBreakthroughFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_rsi_period: PositiveInt = 21
    rsi_limit: PositiveFloat = 30.0
    rsi_bars: PositiveInt = 1
    body_ema_period: PositiveInt = 90
    allow_long: bool = True
    allow_short: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class FastRsiBodyEmaBreakthroughFlip(Strategy):
    """Fast RMA-RSI reversal with EMA body-size filter and RSI reversion exits.

    FMZ index 5774 (鲍威尔指数快速突破策略Fast-RSI-Breakthrough-Strategy.md). Long on
    bearish bar when fast RSI is below the lower band and body exceeds EMA(body)/4;
    short on bullish bar when RSI is above the upper band with the same body gate;
    ``strategy.close_all`` when RSI reverts through the band with body > EMA/2.
    Source ``period: 3h`` → ``1-HOUR-LAST-EXTERNAL`` (Binance no 3h); lengths scaled
    3× (RSI 7→21, body EMA 30→90).

    Managed runtime contract: one netting position. Openings are sized by the
    shared capital-fraction decision against the Runtime exposure snapshot. A
    flip closes reduce-only first and opens the new side only once the strategy
    is flat with no working orders. The added ``stop_loss_pct`` loss exit (not in
    the source) is measured from the actual average fill on completed bars; a hit
    cancels orders and latches reduce-only closes until actually flat.
    """

    def __init__(self, config: FastRsiBodyEmaBreakthroughFlipConfig) -> None:
        super().__init__(config)
        if config.rsi_limit >= 50.0:
            raise ValueError("rsi_limit must be below 50")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        rsi_period = int(config.fast_rsi_period)
        self._up_rma = _Rma(rsi_period)
        self._down_rma = _Rma(rsi_period)
        self._body_ema = ExponentialMovingAverage(int(config.body_ema_period))
        self._ups: deque[int] = deque(maxlen=int(config.rsi_bars))
        self._dns: deque[int] = deque(maxlen=int(config.rsi_bars))
        self._prev_close: float | None = None
        self._fast_rsi = 0.0
        self._body_ema_val = 0.0
        self._bar_dir = 0
        self._exit_signal = False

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
        # A flip that could not open before the next bar is stale.
        self._pending_reversal = None
        long_sig, short_sig = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if not self._exit_pending and (is_long or is_short) and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._exit_pending = True
        if self._exit_pending:
            # No entry on the exit path, even once the latch releases.
            self._run_exit_latch(is_long, is_short)
            return

        if self._exit_signal and (is_long or is_short):
            if not self._has_pending():
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if self._has_pending() or (not long_sig and not short_sig):
            return

        close = bar.close.as_double()
        if long_sig and self.config.allow_long and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif short_sig and self.config.allow_short and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average fill; a missing fill price latches an exit."""
        entry = self._average_fill()
        if entry is None:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        open_ = bar.open.as_double()
        close = bar.close.as_double()
        body = abs(close - open_)
        self._body_ema.update_raw(body)

        fast_rsi = self._fast_rsi_value(close)
        long_sig = short_sig = False
        self._exit_signal = False

        if fast_rsi is not None and self._body_ema.initialized:
            self._fast_rsi = fast_rsi
            self._body_ema_val = float(self._body_ema.value)
            bar_dir = 1 if close > open_ else -1 if close < open_ else 0
            self._bar_dir = bar_dir
            uplimit = 100.0 - float(self.config.rsi_limit)
            dnlimit = float(self.config.rsi_limit)
            self._ups.append(1 if fast_rsi > uplimit else 0)
            self._dns.append(1 if fast_rsi < dnlimit else 0)
            uprsi = len(self._ups) == int(self.config.rsi_bars) and all(self._ups)
            dnrsi = len(self._dns) == int(self.config.rsi_bars) and all(self._dns)
            abody = self._body_ema_val

            if trade:
                avg_entry = self._avg_entry_price()
                is_long = self.portfolio.is_net_long(self.config.instrument_id)
                is_short = self.portfolio.is_net_short(self.config.instrument_id)
                long_sig = (
                    bar_dir == -1
                    and (avg_entry is None or close < avg_entry)
                    and dnrsi
                    and body > abody / 4.0
                )
                short_sig = (
                    bar_dir == 1
                    and (avg_entry is None or close > avg_entry)
                    and uprsi
                    and body > abody / 4.0
                )
                self._exit_signal = (
                    (is_long and fast_rsi > dnlimit and bar_dir == 1)
                    or (is_short and fast_rsi < uplimit and bar_dir == -1)
                ) and body > abody / 2.0

        return long_sig, short_sig

    def _fast_rsi_value(self, close: float) -> float | None:
        if self._prev_close is None:
            self._prev_close = close
            return None
        change = close - self._prev_close
        self._prev_close = close
        up = self._up_rma.update(max(change, 0.0))
        down = self._down_rma.update(max(-change, 0.0))
        if up is None or down is None:
            return None
        if down == 0.0:
            return 100.0 if up > 0.0 else 0.0
        if up == 0.0:
            return 0.0
        return 100.0 - 100.0 / (1.0 + up / down)

    def _avg_entry_price(self) -> float | None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float) -> Quantity | None:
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

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_fill(self) -> float | None:
        for position in self._open_positions():
            average = float(position.avg_px_open)
            if average > 0.0:
                return average
        return None

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_reversal = None
        self._enter(*pending)

    def on_stop(self) -> None:
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._up_rma.reset()
        self._down_rma.reset()
        self._body_ema.reset()
        self._ups.clear()
        self._dns.clear()
        self._prev_close = None
        self._fast_rsi = 0.0
        self._body_ema_val = 0.0
        self._bar_dir = 0
        self._exit_signal = False
        self._pending_reversal = None
        self._exit_pending = False
