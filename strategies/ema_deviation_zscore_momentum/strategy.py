from __future__ import annotations

from collections import deque
from datetime import timedelta
from statistics import pstdev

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
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema-deviation-zscore-momentum"


class EmaDeviationZscoreMomentumConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 21
    entry_threshold: PositiveFloat = 0.5
    stop_threshold: PositiveFloat = 3.0
    stop_loss_pct: PositiveFloat = 10.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 45
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaDeviationZscoreMomentum(Strategy):
    """EMA deviation Z-score threshold entries with symmetric exits and Z stops.

    FMZ index 3080 — 基于动量和标准差的黄金交易策略All-About-Momentum-Trading-Strategy-with-Stop-Loss-for-Gold.md.
    Pine ``z = (close - ema) / stdev(close - ema, ema_length)`` using population
    ``ta.stdev``. Long on cross above +0.5, short on cross below -0.5; exits on
    threshold re-cross; stop on cross beyond +/-3. Source XAU/GC → BTCUSDT-PERP
    (ETH/SOL/HYPE perps are acceptable sweep proxies on Binance futures).
    Bar TF: source ``period: 4h`` → ``4-HOUR-LAST-EXTERNAL``.

    Review 2026-08-13: Pine processes ``strategy.entry`` before ``strategy.close``;
    reorder so same-bar entry plus Z stop (e.g. cross 0.5 then 3) flattens.

    Managed runtime contract: one netting position. Openings are sized by the shared
    capital-fraction decision (``initial_capital x leverage x order_fraction``) against
    the Runtime exposure snapshot. A reversal closes the old side reduce-only first and
    opens the new side only once flat with no working orders; when the new side's exit
    or Z stop fires on the same bar (Pine entry-then-close), only the close is sent. The
    Z "stop" fires on a favourable-side extreme, so a migration-added loss exit
    ``stop_loss_pct`` from the actual average fill is checked on completed bar lows
    (long) / highs (short). It is derived from the cached position on every bar, so a
    restarted position is protected without stored state; it cancels open orders and
    latches reduce-only closes until actually flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversals, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: EmaDeviationZscoreMomentumConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        ema_len = int(config.ema_length)
        self._deviations: deque[float] = deque(maxlen=ema_len)
        self._prev_z: float | None = None
        self._exit_pending = False
        self._pending_entry: tuple[OrderSide, float] | None = None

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
            self._advance(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar.close.as_double())
        # A reversal that could not open before the next bar is stale; the new bar decides.
        self._pending_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and self._stop_hit(bar)):
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return

        long_entry, short_entry, long_exit, short_exit, long_stop, short_stop = signals
        close = bar.close.as_double()
        allow_long = self.config.allow_long
        allow_short = self.config.allow_short
        long_close = allow_long and (long_exit or long_stop)
        short_close = allow_short and (short_exit or short_stop)

        if allow_long and long_entry and not is_long:
            if is_short:
                # Pine entry-then-close: a same-bar long close leaves the account flat.
                if long_close:
                    self.close_all_positions(instrument_id, reduce_only=True)
                else:
                    self._reverse(OrderSide.BUY, close)
                return
            # The same-bar close in the source finds no filled position to close.
            self._enter(OrderSide.BUY, close)
            return
        if allow_short and short_entry and not is_short:
            if is_long:
                if short_close:
                    self.close_all_positions(instrument_id, reduce_only=True)
                else:
                    self._reverse(OrderSide.SELL, close)
                return
            self._enter(OrderSide.SELL, close)
            return

        if is_long and long_close:
            self.close_all_positions(instrument_id, reduce_only=True)
        elif is_short and short_close:
            self.close_all_positions(instrument_id, reduce_only=True)

    def _advance(self, close: float) -> tuple[bool, bool, bool, bool, bool, bool] | None:
        prev_z = self._prev_z
        self._ema.update_raw(close)
        if not self._ema.initialized:
            return None
        deviation = close - self._ema.value
        self._deviations.append(deviation)
        if len(self._deviations) < int(self.config.ema_length):
            return None
        stdev = pstdev(self._deviations)
        z = deviation / stdev if stdev > 0.0 else 0.0
        if prev_z is None:
            self._prev_z = z
            return None

        entry = float(self.config.entry_threshold)
        stop = float(self.config.stop_threshold)
        long_entry = prev_z <= entry and z > entry
        short_entry = prev_z >= -entry and z < -entry
        long_exit = prev_z >= entry and z < entry
        short_exit = prev_z <= -entry and z > -entry
        long_stop = prev_z <= stop and z > stop
        short_stop = prev_z >= -stop and z < -stop
        self._prev_z = z
        return long_entry, short_entry, long_exit, short_exit, long_stop, short_stop

    # ------------------------------------------------------------ risk exits

    def on_position_closed(self, event) -> None:
        if self._exit_pending:
            if not self._open_positions() and not self._has_pending():
                self._exit_pending = False
            return
        self._try_pending_entry()

    def _stop_hit(self, bar: Bar) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        positions = self._open_positions()
        if not positions:
            # Net position without a strategy position record: exit rather than hold it.
            return True
        pct = float(self.config.stop_loss_pct)
        for position in positions:
            average = float(position.avg_px_open)
            if average <= 0.0:
                return True
            if position.is_long and bar.low.as_double() * 100.0 <= average * (100.0 - pct):
                return True
            if position.is_short and bar.high.as_double() * 100.0 >= average * (100.0 + pct):
                return True
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    # --------------------------------------------------------------- openings

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite side reduce-only; open only once flat with nothing pending."""
        self._pending_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_entry(self) -> None:
        pending = self._pending_entry
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_entry = None
        self._enter(*pending)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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

    def _qty(self, price: float):
        """Size the opening order from the Runtime snapshot (never assumes flat/zero)."""
        assert self.instrument is not None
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
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema.reset()
        self._deviations.clear()
        self._prev_z = None
        self._exit_pending = False
        self._pending_entry = None
