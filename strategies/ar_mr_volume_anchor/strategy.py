"""Volume-anchor recovery episodes with one shared managed NAV."""
from __future__ import annotations

from types import SimpleNamespace

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from .execution import VolumeAnchorLeg, excursion_fade_direction, short_stress_allowed, trend_alignment

class ArMrVolumeAnchorRotationConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_ids: tuple[InstrumentId, ...]
    bar_types: tuple[BarType, ...]
    signal_bar_spec: str = "3-MINUTE-LAST-INTERNAL"
    lookback: PositiveInt = 12
    atr_length: PositiveInt = 14
    deviation_atr: PositiveFloat = 0.7
    stop_atr: PositiveFloat = 5.0
    short_stop_atr: PositiveFloat = 5.0
    take_profit_atr: PositiveFloat = 1.5
    min_stop_bps: PositiveFloat = 20.0
    max_hold_bars: PositiveInt = 20
    short_max_hold_bars: PositiveInt = 16
    entry_offset_bps: PositiveFloat = 2.0
    exit_offset_bps: PositiveFloat = 2.0
    entry_ttl_bars: PositiveInt = 1
    mean_exit: bool = False
    resting_target: bool = True
    allow_long: bool = True
    allow_short: bool = True
    trend_filter: bool = False
    trend_length: PositiveInt = 120
    trend_slope_bars: PositiveInt = 1
    slope_only: bool = False
    max_short_atr_bps: float = 0.0
    maker_time_exit: bool = False
    exit_grace_bars: PositiveInt = 3
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.5
    max_equivalent_leverage: PositiveFloat = 1.0

    minimum_excursion_bps: float = 0.0
    max_sync_lag_bars: PositiveInt = 2


_SUPPORTED_BASES = ("BTC", "ETH", "SOL")
_QUOTES = ("USDT", "USDC", "USD")


def _supported_base(instrument_id: InstrumentId) -> str | None:
    """BTC, ETH or SOL from a catalog perpetual id; None for any other symbol."""
    symbol = str(instrument_id).rsplit(".", 1)[0]
    if symbol.startswith("PF_"):
        symbol = symbol[3:]
        if symbol.startswith("XBT"):
            symbol = "BTC" + symbol[3:]
    for base in _SUPPORTED_BASES:
        if not symbol.startswith(base):
            continue
        rest = symbol[len(base):]
        # Lighter 永续只按基础币命名（SOL-PERP），名字里没有报价币。
        if rest == "-PERP":
            return base
        if any(rest == quote or rest.startswith((quote, f"_{quote}", f"-{quote}")) for quote in _QUOTES):
            return base
    return None


def choose_recovery(candidates, minimum_excursion_bps=0.0):
    """Rank only fresh eligible episodes by the excursion's price-basis magnitude."""
    eligible = [row for row in candidates if row["score_bps"] >= minimum_excursion_bps]
    return max(eligible, key=lambda row: (row["score_bps"], str(row["instrument_id"])), default=None)


class ArMrVolumeAnchorRotation(Strategy):
    """Flat-only recovery selection; ranking never forces an existing position out."""

    def __init__(self, config: ArMrVolumeAnchorRotationConfig):
        super().__init__(config)
        ids, bars = tuple(config.instrument_ids), tuple(config.bar_types)
        if not 1 <= len(ids) <= 3 or len(bars) != len(ids) or len(set(ids)) != len(ids):
            raise ValueError("one to three unique instruments and matching bars are required")
        if len({str(i.venue) for i in ids}) != 1:
            raise ValueError("one venue is required")
        if any(_supported_base(i) is None for i in ids):
            raise ValueError("only BTC, ETH and SOL are supported")
        if any(bar.instrument_id != ident for ident, bar in zip(ids, bars)):
            raise ValueError("each bar must match its instrument")
        if config.minimum_excursion_bps < 0:
            raise ValueError("minimum excursion must be nonnegative")
        if config.max_short_atr_bps < 0:
            raise ValueError("max_short_atr_bps must be nonnegative")
        self.legs = {}
        self._latest_bars = {}
        self._selected = self._selection_ts = self._last_decision_ts = None
        self._faulted = False

    def on_start(self):
        values = {name: getattr(self.config, name) for name in self.config.__struct_fields__}
        # Construct every leg before subscribing so historical callbacks route safely.
        for ident, bar_type in zip(self.config.instrument_ids, self.config.bar_types):
            if self.cache.instrument(ident) is None:
                self._faulted = True
                self.stop()
                return
            values_for_leg = dict(values, instrument_id=ident, bar_type=bar_type)
            self.legs[ident] = VolumeAnchorLeg(SimpleNamespace(**values_for_leg), self)
        for leg in self.legs.values():
            leg.on_start()

    def _portfolio_busy(self):
        return any(leg._positions() or leg._pending() for leg in self.legs.values())

    def can_open(self, instrument_id):
        if self._faulted or instrument_id != self._selected or self._selection_ts is None:
            return False
        if any(leg._faulted for leg in self.legs.values()) or self._portfolio_busy():
            return False
        return (len(self._latest_bars) == len(self.legs)
                and all(bar.ts_event == self._selection_ts for bar in self._latest_bars.values()))

    def on_historical_data(self, data):
        if isinstance(data, Bar):
            leg = self.legs.get(data.bar_type.instrument_id)
            if leg is not None:
                leg.on_historical_data(data)

    def _candidates(self):
        candidates = []
        for ident, leg in self.legs.items():
            values = leg._last_values
            if values is None:
                continue
            previous, current, atr = values
            direction = excursion_fade_direction(previous, current, self.config.deviation_atr)
            if not direction or (direction > 0 and not self.config.allow_long) or (direction < 0 and not self.config.allow_short):
                continue
            close = self._latest_bars[ident].close.as_double()
            if not short_stress_allowed(direction, atr, close, self.config.max_short_atr_bps):
                continue
            if self.config.trend_filter and not trend_alignment(
                direction, close, leg._trend_mean, leg._trend_delta, self.config.slope_only
            ):
                continue
            candidates.append(dict(instrument_id=ident, direction=direction, close=close,
                                   atr=atr, score_bps=abs(previous)*atr/close*10000))
        return candidates

    def on_bar(self, bar):
        leg = self.legs.get(bar.bar_type.instrument_id)
        if leg is None or bar.bar_type != leg.signal_bar_type:
            return
        # Individual risk handling always runs immediately, before cross-asset synchronization.
        self._selected = self._selection_ts = None
        leg.on_bar(bar)
        self._latest_bars[bar.bar_type.instrument_id] = bar
        interval_ns = int(leg.signal_bar_type.spec.timedelta.total_seconds()*1_000_000_000)
        if any(bar.ts_event - item.ts_event > self.config.max_sync_lag_bars*interval_ns
               for item in self._latest_bars.values()):
            self._faulted = True
            for item in self.legs.values():
                item._faulted = True
                if item._positions() or item._pending():
                    item._close()
            return
        if len(self._latest_bars) != len(self.legs):
            return
        timestamps = {item.ts_event for item in self._latest_bars.values()}
        if len(timestamps) != 1 or bar.ts_event == self._last_decision_ts:
            return
        self._last_decision_ts = bar.ts_event
        self._selection_ts = bar.ts_event
        if self._faulted or any(item._faulted for item in self.legs.values()) or self._portfolio_busy():
            return
        candidate = choose_recovery(self._candidates(), self.config.minimum_excursion_bps)
        if candidate is None:
            return
        self._selected = candidate["instrument_id"]
        self.legs[self._selected]._enter(candidate["direction"], candidate["close"], candidate["atr"])

    def _route(self, event, method):
        leg = self.legs.get(getattr(event, "instrument_id", None))
        if leg is None:
            self._faulted = True
            return
        getattr(leg, method)(event)

    def on_order_filled(self, event):
        self._route(event, "on_order_filled")

    def on_order_rejected(self, event):
        self._route(event, "on_order_rejected")

    def on_order_denied(self, event):
        self._route(event, "on_order_denied")

    def on_order_canceled(self, event):
        self._route(event, "on_order_canceled")

    def on_order_cancel_rejected(self, event):
        self._route(event, "on_order_cancel_rejected")

    def on_order_expired(self, event):
        self._route(event, "on_order_expired")

    def on_position_closed(self, event):
        self._route(event, "on_position_closed")

    def on_stop(self):
        for leg in self.legs.values():
            leg.on_stop()

    def on_reset(self):
        self.legs.clear()
        self._latest_bars.clear()
        self._selected = self._selection_ts = self._last_decision_ts = None
        self._faulted = False

