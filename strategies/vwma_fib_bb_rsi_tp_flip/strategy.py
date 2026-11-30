from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "vwma-fib-bb-rsi-tp-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _pine_stdev(values: list[float]) -> float:
    mean = sum(values) / len(values)
    var = sum((x - mean) ** 2 for x in values) / len(values)
    return var**0.5


class VwmaFibBbRsiTpFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    vwma_length: PositiveInt = 200
    deviation_mult: PositiveFloat = 3.0
    band_dev_factor: PositiveFloat = 1.0
    rsi_length: PositiveInt = 14
    profit_target_pct: PositiveFloat = 2.0
    rsi_exit_long: PositiveFloat = 0.30
    rsi_exit_short: PositiveFloat = 0.70
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36

class VwmaFibBbRsiTpFlip(Strategy):
    """VWMA Fibonacci-band breakout with RSI and percent take-profit exits.

    FMZ index 4690 (Fibonacci-Bollinger-Bands-with-RSI-Dynamic-Take-Profit-Strategy.md).
    Bands: ``vwma(hlc3, 200) ± 1 × (3 × stdev(hlc3, 200))``. Long on
    ``crossover(close, upper)``; short on ``crossunder(close, lower)``. Exit long
    when close reaches +2% from entry or RSI < 30 (Pine 0–100; Nautilus RSI 0–1);
    exit short at −2% or RSI > 70. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``); the legacy percent-of-balance
    ``notional_fraction`` maps to ``leverage × order_fraction`` of ``initial_capital``.
    When a close is submitted on the bar (exit or flip), the new side opens only in
    ``on_position_closed`` once flat with no pending orders. The source has no loss exit,
    so a ``stop_loss_pct`` stop from the actual average fill (``avg_px_open``) is checked
    on completed bars; it cancels open orders and closes reduce-only, latched until flat
    with nothing pending. After a restart the take-profit anchor is the average fill.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    percent loss exit from avg_px_open, exit latch and restart-safe take-profit anchor.
    """

    def __init__(self, config: VwmaFibBbRsiTpFlipConfig) -> None:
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
        self.signal_bar_type = config.bar_type
        length = int(config.vwma_length)
        self._hlc3: deque[float] = deque(maxlen=length)
        self._volumes: deque[float] = deque(maxlen=length)
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._prev_close: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None
        self._entry_price = 0.0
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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        was_long = is_long = self.portfolio.is_net_long(trade_id)
        was_short = is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            self._entry_price = 0.0
            if self._latch_exit(in_position):
                return
            was_long = was_short = is_long = is_short = in_position = False
        if self._has_pending():
            return
        if in_position and self._entry_price <= 0.0:
            # Restart: the take-profit anchor becomes the actual average fill.
            self._entry_price = self._average_entry()
        close = bar.close.as_double()

        closing = False
        if is_long and self._should_exit_long(close):
            self.close_all_positions(trade_id, reduce_only=True)
            self._entry_price = 0.0
            is_long = False
            closing = True
        elif is_short and self._should_exit_short(close):
            self.close_all_positions(trade_id, reduce_only=True)
            self._entry_price = 0.0
            is_short = False
            closing = True

        signals = self._advance(bar, trade=True)
        if signals is None:
            return
        buy_sig, sell_sig = signals
        entry: tuple[OrderSide, float] | None = None
        if buy_sig:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
                closing = True
            if not was_long:
                entry = (OrderSide.BUY, close)
        elif sell_sig:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
                closing = True
            if not was_short:
                entry = (OrderSide.SELL, close)
        if entry is None:
            return
        if closing:
            # Close the old side first; open only once actually flat.
            self._entry_price = 0.0
            self._deferred_entry = entry
            return
        self._open(*entry)

    def _should_exit_long(self, close: float) -> bool:
        if self._entry_price <= 0.0:
            return False
        tp = self._entry_price * (1.0 + float(self.config.profit_target_pct) / 100.0)
        rsi = self._rsi.value if self._rsi.initialized else 0.5
        return close >= tp or rsi < float(self.config.rsi_exit_long)

    def _should_exit_short(self, close: float) -> bool:
        if self._entry_price <= 0.0:
            return False
        tp = self._entry_price * (1.0 - float(self.config.profit_target_pct) / 100.0)
        rsi = self._rsi.value if self._rsi.initialized else 0.5
        return close <= tp or rsi > float(self.config.rsi_exit_short)

    def _bands(self) -> tuple[float, float, float] | None:
        length = int(self.config.vwma_length)
        if len(self._hlc3) < length or len(self._volumes) < length:
            return None
        hlc3 = list(self._hlc3)
        volumes = list(self._volumes)
        vol_sum = sum(volumes)
        if vol_sum <= 0.0:
            return None
        basis = sum(p * v for p, v in zip(hlc3, volumes)) / vol_sum
        dev = float(self.config.deviation_mult) * _pine_stdev(hlc3)
        band = float(self.config.band_dev_factor) * dev
        return basis, basis + band, basis - band

    def _advance(self, bar: Bar, *, trade: bool):
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        hlc3 = (high + low + close) / 3.0
        prior_close = self._prev_close
        prior_upper = self._prev_upper
        prior_lower = self._prev_lower
        self._hlc3.append(hlc3)
        self._volumes.append(volume)
        self._rsi.update_raw(close)
        levels = self._bands()
        self._prev_close = close
        if levels is None:
            self._prev_upper = None
            self._prev_lower = None
            return None
        _, upper, lower = levels
        self._prev_upper = upper
        self._prev_lower = lower
        if not trade or prior_close is None or prior_upper is None or prior_lower is None:
            return None
        buy_sig = _crossed_over(prior_close, prior_upper, close, upper)
        sell_sig = _crossed_under(prior_close, prior_lower, close, lower)
        return buy_sig, sell_sig

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(*entry)

    def _average_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return max(float(positions[0].avg_px_open), 0.0)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _open(self, side: OrderSide, price: float) -> bool:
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
        self._entry_price = price
        return True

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
    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._hlc3.clear()
        self._volumes.clear()
        self._rsi.reset()
        self._prev_close = None
        self._prev_upper = None
        self._prev_lower = None
        self._entry_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
