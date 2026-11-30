from __future__ import annotations

from datetime import datetime, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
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


STRATEGY_SLUG = "multi-bar-direction-reversal"


class MultiBarDirectionReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    time_zone_offset: int = 7
    from_hour: int = 5
    from_minute: int = 0
    to_hour: int = 4
    to_minute: int = 59
    enable_set2: bool = True
    enable_set3: bool = True
    enable_set4: bool = True
    enable_set5: bool = True
    continuation_threshold_pct: float = 50.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class MultiBarDirectionReversal(Strategy):
    """Cumulative same-direction bar statistics reversal flip.

    FMZ index 3738 (多Bar同向策略Multi-Bar-Direction-Strategy.md). Executable Pine v4 tracks
    cumulative 2–7 bar same-direction counts during the counting window and trading session;
    long when downward continuation probability is below 50% with the specific count-equality
    legs (``yTech``), short on the mirrored ``xTech`` legs. ``strategy.close_all`` on
    ``barstate.isnew`` is applied at each new bar before entries. Source ``period: 5m`` →
    ``5-MINUTE-LAST-EXTERNAL``. Managed ``order_fraction`` replaces Pine sizing.

    Managed runtime contract (Strategy Refactor V3): opening orders go only through the
    shared capital-fraction decision with the Runtime exposure snapshot. The source
    ``close_all`` on every new bar is the risk exit (at most one-bar holding, including
    losing positions): any open position is closed reduce-only on every bar until flat, and
    a same-bar entry is deferred until ``on_position_closed`` proves the account flat with
    nothing pending, so it never opens while the old side is live. A leftover position
    after a restart is closed on the first bar.
    """

    def __init__(self, config: MultiBarDirectionReversalConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_bar_type = config.bar_type
        self._blue = {n: 0 for n in range(2, 8)}
        self._red = {n: 0 for n in range(2, 8)}
        self._prev_blue = {n: 0 for n in range(2, 8)}
        self._prev_red = {n: 0 for n in range(2, 8)}
        self._prev_ts: int | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        from datetime import timedelta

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

        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        x_tech, y_tech = self._advance(bar, trade=True)
        close = bar.close.as_double()
        side = OrderSide.BUY if y_tech else OrderSide.SELL if x_tech else None
        if self._is_in_position():
            # Pine close_all on each new bar: every position is held for at most one bar.
            # This repeats on every bar until flat (also after a restart); the new entry
            # opens only once the reduce-only close has left the account flat with nothing
            # pending.
            self._deferred_entry = (side, close) if side is not None else None
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if side is None or self._has_pending():
            return
        self._enter(side, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        in_session = self._in_trading_session(bar.ts_event)

        for n in range(2, 8):
            self._prev_blue[n] = self._blue[n]
            self._prev_red[n] = self._red[n]

        directions = self._bar_directions(bar)
        if in_session:
            for n in range(2, 8):
                if self._consecutive_up(directions, n):
                    self._blue[n] += 1
                if self._consecutive_down(directions, n):
                    self._red[n] += 1

        x_signals: list[bool] = []
        y_signals: list[bool] = []
        sets = [
            True,
            self.config.enable_set2,
            self.config.enable_set3,
            self.config.enable_set4,
            self.config.enable_set5,
        ]
        for k, enabled in enumerate(sets):
            if not enabled:
                x_signals.append(False)
                y_signals.append(False)
                continue
            n = k + 3
            prev_n = k + 2
            pblue = self._pct(self._blue[n], self._blue[prev_n])
            pred = self._pct(self._red[n], self._red[prev_n])
            x_signals.append(
                pblue < self.config.continuation_threshold_pct
                and self._blue[prev_n] > self._prev_blue[prev_n]
                and self._blue[n] == self._prev_blue[n],
            )
            y_signals.append(
                pred < self.config.continuation_threshold_pct
                and self._red[prev_n] > self._prev_red[prev_n]
                and self._red[n] == self._prev_red[n],
            )

        self._prev_ts = bar.ts_event
        if not trade or not in_session:
            return False, False
        return any(x_signals), any(y_signals)

    def _bar_directions(self, bar: Bar) -> list[tuple[float, float]]:
        # Store rolling window of (open, close) per bar via attribute
        if not hasattr(self, "_oc_hist"):
            self._oc_hist: list[tuple[float, float]] = []
        open_px = bar.open.as_double()
        close = bar.close.as_double()
        self._oc_hist.append((open_px, close))
        if len(self._oc_hist) > 8:
            self._oc_hist = self._oc_hist[-8:]
        return self._oc_hist

    @staticmethod
    def _consecutive_up(history: list[tuple[float, float]], n: int) -> bool:
        if len(history) < n:
            return False
        tail = history[-n:]
        return all(c > o for o, c in tail)

    @staticmethod
    def _consecutive_down(history: list[tuple[float, float]], n: int) -> bool:
        if len(history) < n:
            return False
        tail = history[-n:]
        return all(c < o for o, c in tail)

    @staticmethod
    def _pct(numerator: int, denominator: int) -> float:
        if denominator <= 0:
            return 100.0
        return 100.0 * numerator / denominator

    def _in_trading_session(self, ts_event: int) -> bool:
        dt = datetime.fromtimestamp(ts_event / 1_000_000_000, tz=timezone.utc)
        tz = int(self.config.time_zone_offset)
        from_h = int(self.config.from_hour)
        to_h = int(self.config.to_hour)
        gmt_h = dt.hour
        gmt_m = dt.minute
        gmt_from = (from_h - tz + 24) % 24 if from_h < tz else from_h - tz
        gmt_to = (to_h - tz + 24) % 24 if to_h < tz else to_h - tz
        minutes = gmt_h * 60 + gmt_m
        start = gmt_from * 60 + int(self.config.from_minute)
        end = gmt_to * 60 + int(self.config.to_minute)
        if start <= end:
            return start <= minutes <= end
        return minutes >= start or minutes <= end

    def _is_in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )

    def on_position_closed(self, event) -> None:
        self._try_deferred_entry()

    def on_order_canceled(self, event) -> None:
        self._try_deferred_entry()

    def _try_deferred_entry(self) -> None:
        deferred = self._deferred_entry
        if deferred is None:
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
        self._deferred_entry = None
        self._blue = {n: 0 for n in range(2, 8)}
        self._red = {n: 0 for n in range(2, 8)}
        self._prev_blue = {n: 0 for n in range(2, 8)}
        self._prev_red = {n: 0 for n in range(2, 8)}
        self._prev_ts = None
        if hasattr(self, "_oc_hist"):
            self._oc_hist = []
