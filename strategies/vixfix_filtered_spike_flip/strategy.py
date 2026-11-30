from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "vixfix-filtered-spike-flip"


class VixfixFilteredSpikeFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    lookback_std: PositiveInt = 22
    bollinger_length: PositiveInt = 20
    bollinger_mult: PositiveFloat = 2.0
    percentile_lookback: PositiveInt = 50
    highest_percentile: PositiveFloat = 0.85
    long_term_lookback: PositiveInt = 40
    medium_term_lookback: PositiveInt = 14
    entry_strength_bars: PositiveInt = 3
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 90


class VixfixFilteredSpikeFlip(Strategy):
    """Williams Vix Fix spike fade long and filtered short entries.

    FMZ index 4361 (Williams-VIX-Fix-Strategy.md). Long on ``alert3`` (up-range
    price action after a cooled Vix Fix spike while close is below long/medium
    lookback closes); short on ``alert2`` (Vix Fix spike cooling from upper band
    or percentile high). Pine ``stop=close`` entries are market-on-close here.
    Calendar month/day filters omitted (Pine defaults cover full year). Source
    ``period: 4h`` → ``4-HOUR-LAST-EXTERNAL``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). A
    reversal closes reduce-only first and opens the new side only in
    ``on_position_closed`` once the account is flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry, then latches (cancel
    orders, keep closing) until flat with nothing pending; a position without a strategy
    record is closed the same way.
    """

    def __init__(self, config: VixfixFilteredSpikeFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        maxlen = max(
            config.lookback_std,
            config.long_term_lookback,
            config.entry_strength_bars,
            config.percentile_lookback,
        ) + 2
        self._close_hist: deque[float] = deque(maxlen=maxlen)
        self._low_hist: deque[float] = deque(maxlen=config.lookback_std + 2)
        self._high_hist: deque[float] = deque(maxlen=3)
        self._open_hist: deque[float] = deque(maxlen=3)
        self._wvf_hist: deque[float] = deque(
            maxlen=max(config.bollinger_length, config.percentile_lookback) + 2,
        )
        self._prev_wvf: float | None = None
        self._prev_upper: float | None = None
        self._prev_range_high: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple | None = None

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_sig, short_sig = self._advance(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if long_sig is None or self._has_pending():
            return
        side = None
        if long_sig and self.config.allow_long and not is_long:
            side = OrderSide.BUY
        elif short_sig and self.config.allow_short and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if in_position:
            # Close reduce-only first; the new side opens only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        self._enter(side, close)

    def _advance(self, bar: Bar) -> tuple[bool | None, bool | None]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        open_px = bar.open.as_double()
        self._close_hist.append(close)
        self._low_hist.append(low)
        self._high_hist.append(high)
        self._open_hist.append(open_px)

        long_sig: bool | None = None
        short_sig: bool | None = None
        pd = int(self.config.lookback_std)
        if len(self._close_hist) >= pd + 1 and len(self._low_hist) >= pd:
            closes = list(self._close_hist)
            highest_close = max(closes[-pd:])
            wvf = 0.0 if highest_close == 0.0 else ((highest_close - low) / highest_close) * 100.0
            self._wvf_hist.append(wvf)

            bbl = int(self.config.bollinger_length)
            upper_band = range_high = float("inf")
            if len(self._wvf_hist) >= bbl:
                window = list(self._wvf_hist)[-bbl:]
                mid = sum(window) / len(window)
                stdev = sqrt(sum((x - mid) ** 2 for x in window) / len(window))
                upper_band = mid + float(self.config.bollinger_mult) * stdev
            lb = int(self.config.percentile_lookback)
            if len(self._wvf_hist) >= lb:
                range_high = max(list(self._wvf_hist)[-lb:]) * float(self.config.highest_percentile)

            prev_wvf = self._prev_wvf
            prev_upper = self._prev_upper
            prev_range_high = self._prev_range_high
            filtered = False
            if prev_wvf is not None and prev_upper is not None and prev_range_high is not None:
                was_spike = prev_wvf >= prev_upper or prev_wvf >= prev_range_high
                now_cooled = wvf < upper_band and wvf < range_high
                filtered = was_spike and now_cooled

            lows = list(self._low_hist)
            highs = list(self._high_hist)
            opens = list(self._open_hist)
            up_range = len(lows) >= 2 and len(highs) >= 2 and lows[-1] > lows[-2] and close > highs[-2]
            lt = int(self.config.long_term_lookback)
            mt = int(self.config.medium_term_lookback)
            strength = int(self.config.entry_strength_bars)
            below_lt = len(closes) > lt and close < closes[-1 - lt]
            below_mt = len(closes) > mt and close < closes[-1 - mt]
            above_strength = len(closes) > strength and close > closes[-1 - strength]

            alert3 = up_range and above_strength and (below_lt or below_mt) and filtered
            alert2 = filtered

            long_sig = alert3
            short_sig = alert2

            self._prev_wvf = wvf
            self._prev_upper = upper_band
            self._prev_range_high = range_high

        return long_sig, short_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._avg_entry()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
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

    def _avg_entry(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        args = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*args)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._close_hist.clear()
        self._low_hist.clear()
        self._high_hist.clear()
        self._open_hist.clear()
        self._wvf_hist.clear()
        self._prev_wvf = None
        self._prev_upper = None
        self._prev_range_high = None
        self._exit_pending = False
        self._deferred_entry = None
