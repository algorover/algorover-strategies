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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ott-fast-slow-stance-flip"


def _ott_line(
    src_history: deque[float],
    vud: deque[float],
    vdd: deque[float],
    *,
    length: int,
    percent: float,
    mavg: float | None,
    long_stop: float | None,
    short_stop: float | None,
    direction: int,
) -> tuple[float | None, float | None, float | None, int, float | None]:
    if not src_history:
        return mavg, long_stop, short_stop, direction
    src = src_history[-1]
    prev_src = src_history[-2] if len(src_history) >= 2 else src
    vud1 = src - prev_src if src > prev_src else 0.0
    vdd1 = prev_src - src if src < prev_src else 0.0
    vud.append(vud1)
    vdd.append(vdd1)
    if len(vud) > 9:
        vud.popleft()
        vdd.popleft()
    vud_sum = sum(vud)
    vdd_sum = sum(vdd)
    denom = vud_sum + vdd_sum
    vcmo = 0.0 if denom == 0.0 else (vud_sum - vdd_sum) / denom
    valpha = 2.0 / (length + 1.0)
    if mavg is None:
        mavg = valpha * abs(vcmo) * src
    else:
        mavg = valpha * abs(vcmo) * src + (1.0 - valpha * abs(vcmo)) * mavg
    fark = mavg * percent * 0.01
    next_long = mavg - fark
    long_prev = long_stop if long_stop is not None else next_long
    if mavg > long_prev:
        next_long = max(next_long, long_prev)
    next_short = mavg + fark
    short_prev = short_stop if short_stop is not None else next_short
    if mavg < short_prev:
        next_short = min(next_short, short_prev)
    next_dir = direction
    if next_dir == -1 and mavg > short_prev:
        next_dir = 1
    elif next_dir == 1 and mavg < long_prev:
        next_dir = -1
    mt = next_long if next_dir == 1 else next_short
    ott = mt * (200.0 + percent) / 200.0 if mavg > mt else mt * (200.0 - percent) / 200.0
    return mavg, next_long, next_short, next_dir, ott


class OttFastSlowStanceFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ott_fast_percent: PositiveFloat = 3.0
    ott_slow_percent: PositiveFloat = 10.0
    ott_fast_length: PositiveInt = 1
    ott_slow_length: PositiveInt = 1
    allow_long: bool = True
    allow_short: bool = True
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.44


class OttFastSlowStanceFlip(Strategy):
    """Dual OTT fast/slow stance flip with one-shot regime entries.

    FMZ index 5626 (Stochastic-OTT-Trading-Strategy.md). Default ``evaluate Stoch OTT=false``
    so only SMA(1) OTT fast/slow lines drive stance; ``stoppedOutLong/Short`` gate one entry
    per regime. Optional TP/SL default zero and date window omitted. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. Changelog 2026-08-21: initial port.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A flip closes the open
    position reduce-only first and defers the new entry until ``on_position_closed``
    proves the account flat with no pending orders. The source TP/SL default to zero
    (no loss exit); V3 adds ``stop_loss_pct`` from the actual average fill checked on
    completed bars. A stop hit, or a net position without a strategy position record
    (e.g. after a restart), cancels open orders and closes reduce-only, latched until
    actually flat with nothing pending.
    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    added percent stop and exit latch.
    """

    def __init__(self, config: OttFastSlowStanceFlipConfig) -> None:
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
        self._src: deque[float] = deque(maxlen=500)
        self._fast_vud: deque[float] = deque(maxlen=9)
        self._fast_vdd: deque[float] = deque(maxlen=9)
        self._slow_vud: deque[float] = deque(maxlen=9)
        self._slow_vdd: deque[float] = deque(maxlen=9)
        self._fast_mavg: float | None = None
        self._slow_mavg: float | None = None
        self._fast_long_stop: float | None = None
        self._fast_short_stop: float | None = None
        self._slow_long_stop: float | None = None
        self._slow_short_stop: float | None = None
        self._fast_dir = 1
        self._slow_dir = 1
        self._ott_fast: float | None = None
        self._ott_slow: float | None = None
        self._stopped_out_long = False
        self._stopped_out_short = False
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
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        state = self._advance(bar, trade=True)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if state is None or self._has_pending():
            return

        if state["long_stance"] and state["buy_signal"] and self.config.allow_long and not is_long:
            side = OrderSide.BUY
        elif state["short_stance"] and state["sell_signal"] and self.config.allow_short and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        self._src.append(close)
        if len(self._src) < 2:
            return None

        fast_len = int(self.config.ott_fast_length)
        slow_len = int(self.config.ott_slow_length)
        fast_pct = float(self.config.ott_fast_percent)
        slow_pct = float(self.config.ott_slow_percent)

        fast_mavg, self._fast_long_stop, self._fast_short_stop, self._fast_dir, ott_fast = _ott_line(
            self._src,
            self._fast_vud,
            self._fast_vdd,
            length=fast_len,
            percent=fast_pct,
            mavg=self._fast_mavg,
            long_stop=self._fast_long_stop,
            short_stop=self._fast_short_stop,
            direction=self._fast_dir,
        )
        slow_mavg, self._slow_long_stop, self._slow_short_stop, self._slow_dir, ott_slow = _ott_line(
            self._src,
            self._slow_vud,
            self._slow_vdd,
            length=slow_len,
            percent=slow_pct,
            mavg=self._slow_mavg,
            long_stop=self._slow_long_stop,
            short_stop=self._slow_short_stop,
            direction=self._slow_dir,
        )
        self._fast_mavg = fast_mavg
        self._slow_mavg = slow_mavg
        self._ott_fast = ott_fast
        self._ott_slow = ott_slow
        if ott_fast is None or ott_slow is None:
            return None

        long_stance = ott_fast > ott_slow
        short_stance = not long_stance
        buy_signal = long_stance and not self._stopped_out_long
        sell_signal = short_stance and not self._stopped_out_short
        if long_stance:
            self._stopped_out_long = True
            self._stopped_out_short = False
        else:
            self._stopped_out_long = False
            self._stopped_out_short = True
        if not trade:
            return None
        return {
            "long_stance": long_stance,
            "short_stance": short_stance,
            "buy_signal": buy_signal,
            "sell_signal": sell_signal,
        }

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
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _clear_exit_state(self) -> None:
        return None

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
        self._clear_exit_state()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _strategy_position(self):
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return positions[0] if positions else None

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._src.clear()
        self._fast_vud.clear()
        self._fast_vdd.clear()
        self._slow_vud.clear()
        self._slow_vdd.clear()
        self._fast_mavg = None
        self._slow_mavg = None
        self._fast_long_stop = None
        self._fast_short_stop = None
        self._slow_long_stop = None
        self._slow_short_stop = None
        self._fast_dir = 1
        self._slow_dir = 1
        self._ott_fast = None
        self._ott_slow = None
        self._stopped_out_long = False
        self._stopped_out_short = False
        self._exit_pending = False
        self._deferred_entry = None
