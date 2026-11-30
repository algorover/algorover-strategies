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


STRATEGY_SLUG = "donchian-dual-period-long"


class DonchianDualPeriodLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    longer_period: PositiveInt = 260
    shorter_period: PositiveInt = 60
    lookback_bars: PositiveInt = 3
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DonchianDualPeriodLong(Strategy):
    """Dual Donchian period long with multi-bar confirmation exit.

    FMZ index 3267 (Donchain-Channel-Based-Trading-Strategy.md).
    Entry when current high breaches the longer-period upper band and one of the
    prior three bars also tagged its upper band with rising close; exit when low
    breaches the shorter-period lower band with the prior bar also tagging its
    lower band and falling close. KAMA plot and forward-dated ``close_all`` guard
    in Pine are omitted. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``; Pine
    scales ``52/12`` to ``260/60`` on daily charts. ``notional_fraction`` replaces
    Pine default sizing.

    Changelog 2026-08-14: daily Donchian lengths ``260/60`` (Pine ``52*5`` /
    ``12*5``); exit confirmation only bar ``[1]`` (Pine loop breaks after first
    pass); same-bar order entry before ``close_all``.

    Managed runtime contract: one long position, entered only when flat with no
    pending orders and sized by the shared capital-fraction decision against
    the Runtime exposure snapshot (``notional_fraction`` of account balance is
    replaced by ``order_fraction`` of ``initial_capital x leverage``). The added
    ``stop_loss_pct`` loss exit (not in the source) closes when a completed bar
    low breaches the percentage below the actual average entry price. Stop and
    channel exits cancel open orders and close reduce-only through a latch that
    repeats until actually flat with no pending orders. An exit signal on the
    bar that submits a new entry is skipped (the source port's close found no
    filled position on that bar).

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, stop_loss_pct
    loss exit and exit latch.
    """

    def __init__(self, config: DonchianDualPeriodLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        cap = int(config.longer_period) + int(config.lookback_bars) + 4
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._highs: deque[float] = deque(maxlen=cap)
        self._lows: deque[float] = deque(maxlen=cap)
        self._closes: deque[float] = deque(maxlen=cap)
        self._upper_long: deque[float] = deque(maxlen=cap)
        self._lower_short: deque[float] = deque(maxlen=cap)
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
            self._append(bar=data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        entry_sig, exit_sig = self._signals(bar)

        if self._exit_pending or (is_long and self._stop_hit(bar.low.as_double())):
            if self._latch_exit():
                self._append(bar=bar)
                return
            is_long = False
        if self._has_pending():
            self._append(bar=bar)
            return

        close = bar.close.as_double()
        if entry_sig and not is_long:
            self._enter(close)
        elif exit_sig and is_long:
            self._latch_exit()
        self._append(bar=bar)

    def _channel_values(self, bar: Bar) -> tuple[float | None, float | None]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        longer = int(self.config.longer_period)
        shorter = int(self.config.shorter_period)
        highs = list(self._highs) + [high]
        lows = list(self._lows) + [low]
        upper = lower = None
        if len(highs) >= longer:
            upper = max(highs[-longer:])
        if len(lows) >= shorter:
            lower = min(lows[-shorter:])
        return upper, lower

    def _signals(self, bar: Bar) -> tuple[bool, bool]:
        upper_now, lower_now = self._channel_values(bar)
        if upper_now is None or lower_now is None:
            return False, False
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        lookback = int(self.config.lookback_bars)

        highs = list(self._highs)
        lows = list(self._lows)
        closes = list(self._closes)
        uppers = list(self._upper_long)
        lowers = list(self._lower_short)

        entry = False
        for i in range(1, lookback + 1):
            if len(closes) < i or len(uppers) < i:
                continue
            prev_high = highs[-i]
            prev_close = closes[-i]
            prev_upper = uppers[-i]
            if high >= upper_now and close > prev_close and prev_high >= prev_upper:
                entry = True
                break

        exit_sig = False
        if len(closes) >= 1 and len(lowers) >= 1:
            prev_low = lows[-1]
            prev_close = closes[-1]
            prev_lower = lowers[-1]
            exit_sig = (
                low <= lower_now
                and close < prev_close
                and prev_low <= prev_lower
            )
        return entry, exit_sig

    def _append(self, *, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        upper_now, lower_now = self._channel_values(bar)
        if upper_now is not None:
            self._upper_long.append(upper_now)
        if lower_now is not None:
            self._lower_short.append(lower_now)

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

    def _stop_hit(self, low: float) -> bool:
        """Completed-bar loss exit from the actual average entry price."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.BUY,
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
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._upper_long.clear()
        self._lower_short.clear()
