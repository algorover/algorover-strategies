from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


DAY_NS = 24 * 60 * 60 * 1_000_000_000


def contribution_due(last_ns: int | None, current_ns: int, interval_ns: int) -> bool:
    """Return whether the fixed-interval DCA clock has elapsed."""
    return last_ns is None or current_ns - last_ns >= interval_ns


class FixedContributionIntervalDcaLongConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    contribution_usdt: PositiveFloat = 100.0
    period_seconds: PositiveInt = 86_400
    warmup_days: PositiveInt = 7


class FixedContributionIntervalDcaLong(Strategy):
    """Fixed USDT contribution DCA on a wall-clock interval.

    FMZ index 4386 (定期定额投资BTC盈利验证.md). Executable JS buys
    ``FIXED_AMOUNT / ticker.Last`` every ``PERIOD`` seconds with no exit.
    Source ``PERIOD=86400`` → ``1-DAY-LAST-EXTERNAL``; contribution is USDT
    instead of the source's CNY label.
    Review 2026-08-19: warmup bars no longer advance the contribution clock
    without submitting orders.
    """

    def __init__(self, config: FixedContributionIntervalDcaLongConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._last_contribution_ns: int | None = None
        self._interval_ns = int(config.period_seconds) * 1_000_000_000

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
            self._maybe_contribute(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._maybe_contribute(bar, trade=True)

    def _maybe_contribute(self, bar: Bar, *, trade: bool) -> None:
        if not trade:
            return
        if not contribution_due(self._last_contribution_ns, bar.ts_event, self._interval_ns):
            return
        if self._has_pending():
            return

        close = bar.close.as_double()
        if close <= 0.0:
            return
        self._last_contribution_ns = bar.ts_event
        self._submit_contribution(close)

    def _submit_contribution(self, price: float) -> None:
        assert self.instrument is not None
        raw = float(self.config.contribution_usdt) / (price * float(self.instrument.multiplier))
        try:
            quantity = self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._last_contribution_ns = None
