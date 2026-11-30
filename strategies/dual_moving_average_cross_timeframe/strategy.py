from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.contingent_orders import contingent_orders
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


STRATEGY_SLUG = "dual-moving-average-cross-timeframe"


class DualMovingAverageCrossTimeframeConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 6
    slow_length: PositiveInt = 14
    trade_type: str = "LONG"
    use_stop_loss: bool = False
    stop_loss_pct: PositiveFloat = 2.5
    take_profit_pct: PositiveFloat = 5.0
    hard_stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class _EmaJmaCross:
    """Track the source EMA and JMA recurrences and emit strict crosses."""

    def __init__(self, fast_length: int, slow_length: int) -> None:
        self.fast_length = fast_length
        beta = 0.45 * (slow_length - 1) / (0.45 * (slow_length - 1) + 2.0)
        self._ema_alpha = 2.0 / (fast_length + 1.0)
        self._jma_alpha = beta
        self._ema: float | None = None
        self._tmp0 = 0.0
        self._tmp1 = 0.0
        self._tmp3 = 0.0
        self._tmp4 = 0.0
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self.count = 0
        self.slow_length = slow_length

    def update(self, close: float) -> tuple[bool, bool]:
        previous_fast = self._previous_fast
        previous_slow = self._previous_slow

        if self._ema is None:
            self._ema = close
        else:
            self._ema = self._ema_alpha * close + (1.0 - self._ema_alpha) * self._ema

        alpha = self._jma_alpha
        beta = alpha
        tmp0 = (1.0 - alpha) * close + alpha * self._tmp0
        tmp1 = (close - tmp0) * (1.0 - beta) + beta * self._tmp1
        tmp2 = tmp0 + tmp1
        tmp3 = (tmp2 - self._tmp4) * ((1.0 - alpha) ** 2) + (alpha**2) * self._tmp3
        tmp4 = self._tmp4 + tmp3
        self._tmp0 = tmp0
        self._tmp1 = tmp1
        self._tmp3 = tmp3
        self._tmp4 = tmp4

        self.count += 1
        fast = self._ema
        slow = tmp4
        cross_up = False
        cross_down = False
        if (
            self.count > self.slow_length
            and previous_fast is not None
            and previous_slow is not None
        ):
            cross_up = previous_fast <= previous_slow and fast > slow
            cross_down = previous_fast >= previous_slow and fast < slow
        self._previous_fast = fast
        self._previous_slow = slow
        return cross_up, cross_down

    def reset(self) -> None:
        self.__init__(self.fast_length, self.slow_length)


class DualMovingAverageCrossTimeframe(Strategy):
    """Trade same-timeframe EMA(6)/JMA(14) crosses from FMZ strategy 440980.

    Empty Pine resolution inputs inherit the source 1-day chart, so both averages
    consume the configured daily bar stream. LONG is the FMZ default: an upward
    cross enters and a downward cross closes. SHORT and BOTH retain the source's
    selectable direction behavior. Optional protection is submitted as a native
    bracket with stop and take-profit prices measured from the signal close.

    Strategy Refactor V3: opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (current
    equity, gross position and reserved opening orders). An opposite cross
    closes reduce-only first and defers any new entry until
    ``on_position_closed`` proves the account flat with no pending orders. The
    source bracket stop is off by default, so an always-on
    ``hard_stop_loss_pct`` loss exit closes reduce-only when a completed bar
    breaches the percentage from the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending.
    """

    def __init__(self, config: DualMovingAverageCrossTimeframeConfig) -> None:
        super().__init__(config)
        if config.fast_length < 1 or config.slow_length < 1:
            raise ValueError("moving-average lengths must be positive")
        if config.trade_type not in {"LONG", "SHORT", "BOTH", "NONE"}:
            raise ValueError("trade_type must be LONG, SHORT, BOTH, or NONE")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.hard_stop_loss_pct < 100:
            raise ValueError("hard_stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._cross = _EmaJmaCross(int(config.fast_length), int(config.slow_length))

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
        cross_up, cross_down = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        stop_hit = (is_long or is_short) and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit():
                return
            is_long = is_short = False
        if not cross_up and not cross_down:
            return

        if cross_up:
            side, held, opposite = OrderSide.BUY, is_long, is_short
            allowed = self.config.trade_type in {"LONG", "BOTH"}
        else:
            side, held, opposite = OrderSide.SELL, is_short, is_long
            allowed = self.config.trade_type in {"SHORT", "BOTH"}
        close = bar.close.as_double()
        if opposite:
            # Close the opposite side first; open only once actually flat.
            self._close_position()
            if allowed:
                self._deferred_entry = (side, close)
            return
        if allowed and not held:
            self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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


    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.hard_stop_loss_pct)
        # Scaled by 100 so an exact boundary touch is not lost to float rounding.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        cross_up, cross_down = self._cross.update(bar.close.as_double())
        if not trade:
            return False, False
        return cross_up, cross_down

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _close_position(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _enter(self, side: OrderSide, price: float) -> None:
        if self._has_pending():
            return
        quantity = self._qty(price)
        if quantity is None:
            return
        if not self.config.use_stop_loss:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )
            return

        assert self.instrument is not None
        is_buy = side == OrderSide.BUY
        stop_factor = 1.0 - self.config.stop_loss_pct / 100.0 if is_buy else 1.0 + self.config.stop_loss_pct / 100.0
        take_factor = 1.0 + self.config.take_profit_pct / 100.0 if is_buy else 1.0 - self.config.take_profit_pct / 100.0
        orders = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            tp_price=self.instrument.make_price(price * take_factor),
            sl_trigger_price=self.instrument.make_price(price * stop_factor),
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._cross.reset()
