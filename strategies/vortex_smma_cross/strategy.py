from __future__ import annotations

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "vortex-smma-cross"


def _true_range(high: float, low: float, prev_close: float | None) -> float:
    if prev_close is None:
        return high - low
    return max(high - low, abs(high - prev_close), abs(low - prev_close))


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _wma(history: deque[float], value: float, period: int) -> float | None:
    history.append(value)
    if len(history) < period:
        return None
    weights = range(1, period + 1)
    values = list(history)
    return sum(w * v for w, v in zip(weights, values, strict=True)) / sum(weights)


class VortexSmmaCrossConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    vortex_period: PositiveInt = 14
    smooth_length: PositiveInt = 14
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37
    warmup_days: PositiveInt = 30


class VortexSmmaCross(Strategy):
    """Vortex VI+ / VI- SMMA cross with slope filters (SIDD-Vortex).

    FMZ index 2945 (V-Reversal-SMA-Strategy.md). Executable Pine computes VIP/VIM
    from rolling VMP/VMM over summed ATR(1), smooths with WMA-seeded SMMA, and
    enters on SMMA crosses gated by rising/falling of *SMMA VIP* and *raw VIM*
    (Pine assigns risingVIP/fallingVIP to smmaVIP but risingVIM/fallingVIM to VIM).
    Article SMA/trend prose is ignored; marketing title misnames Vortex as
    V-reversal SMA. Four entry
    labels collapse to long/short market flips on combined OR conditions.
    V3: opening size is ``order_fraction`` of ``initial_capital`` x ``leverage`` under the
    Runtime exposure cap; a flip closes reduce-only first and opens the new side once flat.
    ``stop_loss_pct`` (not in the source) exits from the actual average fill with a latch.

    Changelog:
    - 2026-08-12: Gate VIP slopes with SMMA VIP (not raw VIP), matching Pine.
    """

    def __init__(self, config: VortexSmmaCrossConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry = None
        self.signal_bar_type = config.bar_type
        period = int(config.vortex_period)
        smooth = int(config.smooth_length)
        self._vmp: deque[float] = deque(maxlen=period)
        self._vmm: deque[float] = deque(maxlen=period)
        self._str_vals: deque[float] = deque(maxlen=period)
        self._vip_wma_hist: deque[float] = deque(maxlen=smooth)
        self._vim_wma_hist: deque[float] = deque(maxlen=smooth)
        self._smma_vip: float | None = None
        self._smma_vim: float | None = None
        self._prev_smma_vip: float | None = None
        self._prev_smma_vim: float | None = None
        self._prev_vip: float | None = None
        self._prev_vim: float | None = None
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None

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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signal = self._update(bar)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signal is None or self._has_pending():
            return
        price = bar.close.as_double()
        side = None
        if signal == 1 and not is_long:
            side = OrderSide.BUY
        elif signal == -1 and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if is_long or is_short:
            # Close first; the new side opens only once actually flat with nothing pending.
            self._deferred_entry = (side, price)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, price)

    def _update(self, bar: Bar) -> int | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_high = self._prev_high
        prev_low = self._prev_low
        prev_close = self._prev_close
        if prev_high is None or prev_low is None:
            self._stash_bar(high, low, bar.close.as_double())
            return None

        self._vmp.append(abs(high - prev_low))
        self._vmm.append(abs(low - prev_high))
        self._str_vals.append(_true_range(high, low, prev_close))
        period = int(self.config.vortex_period)
        if len(self._str_vals) < period:
            self._stash_bar(high, low, bar.close.as_double())
            return None

        str_sum = sum(self._str_vals)
        if str_sum <= 0.0:
            self._stash_bar(high, low, bar.close.as_double())
            return None

        vip = sum(self._vmp) / str_sum
        vim = sum(self._vmm) / str_sum

        prev_smma_vip = self._smma_vip
        prev_smma_vim = self._smma_vim
        prev_vim = self._prev_vim

        smooth = int(self.config.smooth_length)
        wma_vip = _wma(self._vip_wma_hist, vip, smooth)
        wma_vim = _wma(self._vim_wma_hist, vim, smooth)

        if self._smma_vip is None and wma_vip is not None:
            self._smma_vip = wma_vip
        elif self._smma_vip is not None:
            self._smma_vip = (self._smma_vip * (smooth - 1) + vip) / smooth

        if self._smma_vim is None and wma_vim is not None:
            self._smma_vim = wma_vim
        elif self._smma_vim is not None:
            self._smma_vim = (self._smma_vim * (smooth - 1) + vim) / smooth

        if prev_smma_vip is None or prev_smma_vim is None or self._smma_vip is None or self._smma_vim is None:
            self._prev_smma_vip = self._smma_vip
            self._prev_smma_vim = self._smma_vim
            self._prev_vip = vip
            self._prev_vim = vim
            self._stash_bar(high, low, bar.close.as_double())
            return None

        long_cross = _crossed_over(prev_smma_vip, prev_smma_vim, self._smma_vip, self._smma_vim)
        short_cross = _crossed_over(prev_smma_vim, prev_smma_vip, self._smma_vim, self._smma_vip)
        # Pine: risingVIP/fallingVIP = rising/falling(smmaVIP, 1)
        rising_vip = self._smma_vip > prev_smma_vip
        falling_vip = self._smma_vip < prev_smma_vip
        # Pine: risingVIM/fallingVIM = rising/falling(VIM, 1) on raw VIM
        rising_vim = prev_vim is not None and vim > prev_vim
        falling_vim = prev_vim is not None and vim < prev_vim

        signal: int | None = None
        if long_cross and (falling_vim or rising_vip):
            signal = 1
        elif short_cross and (falling_vip or rising_vim):
            signal = -1

        self._prev_smma_vip = self._smma_vip
        self._prev_smma_vim = self._smma_vim
        self._prev_vip = vip
        self._prev_vim = vim
        self._stash_bar(high, low, bar.close.as_double())
        return signal

    def _stash_bar(self, high: float, low: float, close: float) -> None:
        self._prev_high = high
        self._prev_low = low
        self._prev_close = close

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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._on_flat()
        if self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

    def _on_flat(self) -> None:
        """Hook for clearing per-position state once the position is closed."""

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._vmp.clear()
        self._vmm.clear()
        self._str_vals.clear()
        self._vip_wma_hist.clear()
        self._vim_wma_hist.clear()
        self._smma_vip = None
        self._smma_vim = None
        self._prev_smma_vip = None
        self._prev_smma_vim = None
        self._prev_vip = None
        self._prev_vim = None
        self._prev_high = None
        self._prev_low = None
        self._prev_close = None
