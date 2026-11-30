"""One NETTING strategy identity, one venue, multiple independently traded assets."""
from types import SimpleNamespace
from collections import deque

from algorover_backtest_core.exposure_gate import account_equity, account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from .execution import InstrumentExecution
from .model import ZERO, Frame, number
from .signals import strongest_positive


class MultiInstrumentRotationTestConfig(ManagedStrategyConfig, frozen=True):
    instrument_ids: tuple[InstrumentId, ...]
    bar_types: tuple[BarType, ...]
    decision_interval_seconds: int = 60
    max_bar_age_seconds: int = 60
    order_timeout_seconds: int = 120
    minimum_account_balance: float = 100.0
    take_profit_fraction: float = 0.003
    stop_loss_fraction: float = 0.01
    max_drawdown_fraction: float = 0.05
    max_hold_seconds: int = 300
    max_entries: int = 3
    momentum_lookback_bars: int = 3


class MultiInstrumentRotationTest(Strategy):
    """Positive-momentum rotation; close the old winner before buying the new one."""

    def __init__(self, config: MultiInstrumentRotationTestConfig):
        super().__init__(config)
        self.legs = {}
        self.bars = {}
        self.history = {}
        self.selected = None
        self.selection_ts = None
        self.peak_equity = number(config.initial_capital)
        self.account_halted = False
        self.started = False

    def on_start(self):
        c = self.config
        ids = tuple(c.instrument_ids)
        if c.momentum_lookback_bars < 2:
            raise ValueError("MOMENTUM_LOOKBACK_TOO_SHORT")
        if len(ids) < 2 or len(ids) != len(c.bar_types) or len(set(ids)) != len(ids):
            raise ValueError('UNIQUE_MATCHING_MULTIPLE_INSTRUMENTS_REQUIRED')
        if len({str(i.venue) for i in ids}) != 1:
            raise ValueError('SINGLE_VENUE_REQUIRED')
        if c.oms_type != 'NETTING':
            raise ValueError('NETTING_REQUIRED')
        if self.cache.positions_open() or self.cache.orders_open() or self.cache.orders_inflight():
            raise ValueError('INDEPENDENT_FLAT_ACCOUNT_REQUIRED')
        # Validate all configurations before subscribing any of the legs.
        fields = ('initial_capital', 'leverage', 'order_fraction', 'max_equivalent_leverage',
                  'max_total_exposure_fraction', 'oms_type', 'decision_interval_seconds',
                  'max_bar_age_seconds', 'order_timeout_seconds', 'minimum_account_balance',
                  'take_profit_fraction', 'stop_loss_fraction', 'max_drawdown_fraction',
                  'max_hold_seconds', 'max_entries')
        for ident, bar_type in zip(ids, c.bar_types):
            values = {field: getattr(c, field) for field in fields}
            leg = InstrumentExecution(SimpleNamespace(**values, instrument_id=ident, bar_type=bar_type), self)
            leg.validate_market_config()
            self.legs[ident] = leg
            self.history[ident] = deque(maxlen=c.momentum_lookback_bars)
        for leg in self.legs.values():
            leg.on_start()
            # Account drawdown is owned here, never three independent peaks.
            leg.model.peak_equity = self.peak_equity
        self.started = True

    def exposure_snapshot(self):
        # Never use BTC's close as fallback for ETH or SOL. The audited native
        # cache resolves each instrument's own bar/quote/trade price.
        return account_exposure_snapshot(self.portfolio, self.cache, self.config.instrument_ids)

    def can_open(self, instrument_id):
        if instrument_id != self.selected or self.selection_ts is None:
            return False
        if any(leg.actual_position() or leg.model.pending is not None
               for ident, leg in self.legs.items() if ident != instrument_id):
            return False
        if self.account_halted or any(leg.execution_uncertain for leg in self.legs.values()):
            return False
        if any(b.ts_event != self.selection_ts for b in self.bars.values()):
            return False
        now = self.clock.timestamp_ns()
        return all(ident in self.bars and
                   0 <= now - self.bars[ident].ts_event <= self.config.max_bar_age_seconds * 1_000_000_000
                   for ident in self.config.instrument_ids)

    def check_account_risk(self):
        first = next(iter(self.legs.values()))
        try:
            equity = number(account_equity(self.portfolio, currency='USDT', venue=first.instrument_id.venue))
        except (AttributeError, TypeError, ValueError, ArithmeticError):
            # Unknown equity prevents entries through exposure_snapshot; price
            # stops and time exits remain available on each instrument's bars.
            return
        self.peak_equity = max(self.peak_equity, equity)
        if equity <= self.peak_equity * (1 - number(self.config.max_drawdown_fraction)):
            if not self.account_halted:
                first.event('risk.triggered', reason='ACCOUNT_MAX_DRAWDOWN', equity=str(equity))
            self.account_halted = True
            for leg in self.legs.values():
                leg.model.halted = True
                leg.model.exit_reason = 'ACCOUNT_MAX_DRAWDOWN'
                if leg.model.pending is not None and not leg.model.pending.reduce_only:
                    leg.cancel_pending()
        for leg in self.legs.values():
            leg.model.peak_equity = self.peak_equity

    def on_bar(self, bar):
        if not self.started:
            return
        ident = bar.bar_type.instrument_id
        leg = self.legs.get(ident)
        if leg is None or bar.bar_type != leg.config.bar_type:
            return
        now = self.clock.timestamp_ns()
        previous = self.bars.get(ident)
        if (previous is not None and bar.ts_event <= previous.ts_event
                or not 0 <= now - bar.ts_event <= self.config.max_bar_age_seconds * 1_000_000_000):
            return
        if number(bar.close) <= ZERO:
            return
        self.bars[ident] = bar
        self.history[ident].append((bar.ts_event, number(bar.close)))
        for item in self.legs.values():
            item.settle_terminals()
            item.cancel_timed_out(int(now // 1_000_000_000))
        # Foreign exposure violates the independent-account startup contract.
        if any(p.instrument_id not in self.legs for p in self.cache.positions_open()):
            for item in self.legs.values():
                item.model.entries_blocked = True
        self.check_account_risk()
        # Risk exits never wait for a synchronized ranking window.
        frame = Frame(int(bar.ts_event // 1_000_000_000), number(bar.close), number(bar.close), None)
        reason = leg.model.exit_reason or leg.model.risk_exit(frame)
        if reason:
            if leg.model.exit_reason is None:
                leg.event('risk.triggered', reason=reason, position=str(leg.model.position))
            leg.model.exit_reason = reason
            leg.on_bar(bar)
        aligned = (len(self.bars) == len(self.legs)
                   and len({b.ts_event for b in self.bars.values()}) == 1)
        if not aligned:
            return
        if any(len(history) < self.config.momentum_lookback_bars for history in self.history.values()):
            return
        timestamps = [tuple(t for t, _ in history) for history in self.history.values()]
        if len(set(timestamps)) != 1:
            return  # Compare identical windows, not different missing-bar paths.
        if any(b - a != 60 * 1_000_000_000 for a, b in zip(timestamps[0], timestamps[0][1:])):
            return
        previous_selection = self.selected
        self.selected = strongest_positive(self.history)
        if self.selected != previous_selection:
            leg.event('strategy.rotation', previous=str(previous_selection), selected=str(self.selected))
        self.selection_ts = bar.ts_event
        for key, item in self.legs.items():
            if key != self.selected:
                if item.model.position or item.model.pending is not None:
                    item.model.exit_reason = item.model.exit_reason or 'ROTATION'
                    if item.model.pending is not None and not item.model.pending.reduce_only:
                        item.cancel_pending()
            item.on_bar(self.bars[key])

    def _order_event(self, event, method):
        # Instrument plus client ID isolates identical per-leg sequence numbers.
        leg = self.legs.get(event.instrument_id)
        if leg is not None and str(event.client_order_id) in leg.model_ids:
            getattr(leg, method)(event)

    def on_order_filled(self, event):
        self._order_event(event, 'on_order_filled')

    def on_order_canceled(self, event):
        self._order_event(event, 'on_order_canceled')

    def on_order_expired(self, event):
        self._order_event(event, 'on_order_expired')

    def on_order_denied(self, event):
        self._order_event(event, 'on_order_denied')

    def on_order_rejected(self, event):
        self._order_event(event, 'on_order_rejected')

    def on_order_cancel_rejected(self, event):
        self._order_event(event, 'on_order_cancel_rejected')

    def on_event(self, event):
        leg = self.legs.get(getattr(event, 'instrument_id', None))
        if leg is not None:
            leg.on_event(event)

    def on_stop(self):
        self.started = False
        for leg in self.legs.values():
            leg.on_stop()
