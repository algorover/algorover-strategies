"""Offline regressions: delivered signals, managed sizing, sleeve topology, exits and fault handling."""
import ast
import hashlib
import importlib
import json
import re
import sys
from pathlib import Path
from types import MethodType
from types import SimpleNamespace as NS

import pytest
from algorover_backtest_core.discovery import instantiate_config_class, resolve_strategy
from algorover_backtest_core.order_sizing import ExposureSnapshot, OrderSizingError, OrderSizingErrorCode
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.objects import Price, Quantity

PACKAGE = Path(__file__).resolve().parents[1]
DESC = resolve_strategy(PACKAGE.name, strategies_root=PACKAGE.parent)
BASE = DESC.strategy_cls.__mro__[1]
EXEC = sys.modules[BASE.__module__]
SLUG = "research100-prior-day-range-failure"
N = 10
KIND = "market"
SHORT_ONLY = False
DELIVERED_SHA256 = {
    "__init__.py": "f4d0ce7392ef93511b7d9e594416330e56930f88989f27bd4904cdc900123f61",
    "signals.py": "38cf16548f05648909c805a27b890d6e2b225e1f54f5d82eb095851ed7c399b4",
    "strategy.py": "a0625dc661f9efdcff4f12e3ee904ad3b66f3c7a6e165f20e595fdd504a4461a"
}
METHODS = ("_sizing_signal", "_open", "_positions", "_orders", "_active", "_cancel", "_send", "on_start",
           "_fail", "_flatten", "_guard", "on_bar", "_bar", "_protect", "on_order_filled", "on_position_closed",
           "on_order_rejected", "on_order_denied", "on_order_canceled", "on_order_expired",
           "on_order_cancel_rejected", "on_stop")
HOUR_NS = 3_600_000_000_000


def preset():
    return json.loads((PACKAGE / "configs/default.json").read_text())


def config(**over):
    return instantiate_config_class(DESC.config_cls, {**preset()["strategy"], **over})


def events(capsys):
    return [json.loads(line.removeprefix("EDGE_EVENT ")) for line in capsys.readouterr().out.splitlines()
            if line.startswith("EDGE_EVENT ")]


class Harness:
    """Real BaseStrategy methods bound to a stub carrying cache/order-factory doubles."""

    def __init__(self, **over):
        self.cfg = config(**over)
        self.real = DESC.strategy_cls(self.cfg)
        self.positions, self.orders, self.submitted, self.canceled, self.unsubscribed = [], [], [], [], []
        self.by_id = {}
        self.now = 10 ** 18
        self.counter = 0
        for sleeve in self.real.sleeves.values():
            sleeve.instrument = self.instrument(sleeve.instrument_id)
        f = NS(config=self.cfg, sleeves=self.real.sleeves, order_sleeves={}, audit=self.real.audit, id="S-1",
               portfolio=object(),
               cache=NS(positions_open=lambda strategy_id=None: list(self.positions),
                        orders_open=lambda strategy_id=None: [o for o in self.orders if not o.is_closed],
                        orders_inflight=lambda strategy_id=None: [],
                        order=lambda oid: self.by_id.get(oid)),
               clock=NS(timestamp_ns=lambda: self.now, set_timer=lambda *a, **k: None, cancel_timers=lambda: None),
               order_factory=NS(market=self.maker("MARKET"), limit=self.maker("LIMIT"),
                                stop_market=self.maker("STOP_MARKET"),
                                market_if_touched=self.maker("MARKET_IF_TOUCHED")),
               submit_order=self.submit, cancel_order=self.cancel,
               log=NS(error=lambda *a: None, info=lambda *a: None, warning=lambda *a: None),
               subscribe_bars=lambda bt: None, unsubscribe_bars=self.unsubscribed.append)
        for name in METHODS:
            setattr(f, name, MethodType(BASE.__dict__[name], f))
        self.f = f
        self.sleeve = next(iter(self.real.sleeves.values()))

    @staticmethod
    def instrument(iid):
        return NS(id=iid, multiplier=1.0, min_quantity=None, min_notional=None, max_quantity=None,
                  price_increment=0.01,
                  make_qty=lambda q, round_down=True: Quantity.from_str(f"{int(q * 10) / 10:.1f}"),
                  make_price=lambda p: Price.from_str(f"{p:.2f}"))

    def maker(self, kind):
        def make(**kw):
            self.counter += 1
            return NS(client_order_id=f"O-{self.counter}", order_type=kind, is_closed=False,
                      is_pending_cancel=False, is_reduce_only=bool(kw.get("reduce_only", False)), **kw)
        return make

    def cancel(self, order):
        self.canceled.append(order)
        order.is_pending_cancel = True      # the engine marks the order as pending cancel

    def submit(self, order):
        self.submitted.append(order)
        self.orders.append(order)
        self.by_id[order.client_order_id] = order

    def position(self, long=True, qty="5.0", avg=10.0, sleeve=None):
        sleeve = sleeve or self.sleeve
        p = NS(instrument_id=sleeve.instrument_id, is_long=long, quantity=Quantity.from_str(qty), avg_px_open=avg)
        self.positions.append(p)
        return p

    def working(self, oid, reduce_only=True, closed=False):
        o = NS(client_order_id=oid, instrument_id=self.sleeve.instrument_id, is_closed=closed,
               is_pending_cancel=False, is_reduce_only=reduce_only, order_type="LIMIT")
        self.orders.append(o)
        self.by_id[oid] = o
        return o

    def stream(self, long_entry=False, short_entry=False, long_exit=False, short_exit=False, atr=1.0):
        self.sleeve.stream = NS(update=lambda row: ((long_entry, short_entry, long_exit, short_exit), atr))

    def bar(self, ts=None, close=10.0, sleeve=None):
        sleeve = sleeve or self.sleeve
        ts = ts if ts is not None else (sleeve.last_ns or 0) + HOUR_NS
        return NS(bar_type=sleeve.bar_type, ts_event=ts, open=close, high=close + 0.2, low=close - 0.2,
                  close=close, volume=100.0)


def with_snapshot(monkeypatch, equity=100000.0, gross=0.0, reserved=0.0):
    monkeypatch.setattr(EXEC, "account_exposure_snapshot",
                        lambda *a, **k: ExposureSnapshot(equity, gross, reserved))


# --- discovery, preset and package contract ---------------------------------------------------

def test_native_discovery_and_construction():
    h = Harness()
    assert DESC.strategy_cls.__name__ == "ResearchStrategy"
    assert len(h.real.sleeves) == N == len(h.cfg.instrument_ids)
    for sleeve in h.real.sleeves.values():
        assert sleeve.cap == pytest.approx(h.cfg.initial_capital / N)
        assert sleeve.bar_type.instrument_id == sleeve.instrument_id
    assert h.cfg.max_equivalent_leverage == preset()["strategy"]["max_equivalent_leverage"]


def test_default_preset_declares_the_requested_fee_schedule():
    p = preset()
    assert len(p["backtest"]["venues"]) == 1 and "venue_variants" not in p["backtest"]
    for venue in p["backtest"]["venues"].values():
        assert venue["maker_fee_bps"] == 1.0 and venue["taker_fee_bps"] == 2.5
    assert p["backtest"]["download"] is True
    assert p["strategy"]["leverage"] == 1.0 and p["strategy"]["max_equivalent_leverage"] == 1.0


def test_configuration_is_validated():
    ids = preset()["strategy"]["bar_types"]
    with pytest.raises(ValueError):
        DESC.strategy_cls(config(bar_types=["ZZZUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"] + ids[1:]))
    with pytest.raises(ValueError):
        DESC.strategy_cls(config(leverage=2.0))
    with pytest.raises(ValueError):
        DESC.strategy_cls(config(max_equivalent_leverage=2.0))
    with pytest.raises(ValueError):
        DESC.strategy_cls(config(max_hold=0))
    assert DESC.strategy_cls(config(max_equivalent_leverage=0.5)).config.max_equivalent_leverage == 0.5


def test_package_makes_no_network_or_process_calls():
    forbidden = {"urllib", "http", "requests", "socket", "subprocess", "aiohttp", "httpx", "ssl", "os"}
    for path in PACKAGE.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                imported.add(node.module.split(".")[0])
        assert not imported & forbidden, (path.name, imported & forbidden)
    assert "edgepilot" not in (PACKAGE / "execution.py").read_text(encoding="utf-8")


def test_delivered_modules_are_byte_identical():
    for name, digest in DELIVERED_SHA256.items():
        assert hashlib.sha256((PACKAGE / name).read_bytes()).hexdigest() == digest, name


def test_delivered_signal_stream_emits_entry_flags_on_seeded_random_bars():
    import random
    from importlib import import_module
    signals = import_module(f"{BASE.__module__.rpartition('.')[0]}.signals")
    p = preset()["strategy"]
    trial = dict(family=p["family"], params=p["signal_parameters"], trend_sma=p["trend_sma"])
    stream = signals.StreamingSignals(trial)
    rnd, price, longs, shorts = random.Random(11), 100.0, 0, 0
    for i in range(1, 6001):
        o = price
        price = max(1.0, o * (1.0 + rnd.gauss(0, 0.01)))
        row = dict(open=o, high=max(o, price) * (1.0 + abs(rnd.gauss(0, 0.004))),
                   low=min(o, price) * (1.0 - abs(rnd.gauss(0, 0.004))), close=price,
                   volume=1000.0 * (1.0 + abs(rnd.gauss(0, 0.5))), open_time_ms=i * 3_600_000)
        (long_entry, short_entry, _, _), atr = stream.update(row)
        longs += bool(long_entry)
        shorts += bool(short_entry)
    assert longs > 0 and shorts > 0, (longs, shorts)


# --- managed sizing and the exposure gate -----------------------------------------------------

def open_once(monkeypatch, *, equity=100000.0, gross=0.0, reserved=0.0, side=1, price=10.0, cash=None,
              instrument=None, **over):
    with_snapshot(monkeypatch, equity, gross, reserved)
    h = Harness(**over)
    s = h.sleeve
    quantity = h.f._open(instrument or s.instrument, s.cash if cash is None else cash, s.cap,
                         h.cfg.order_fraction, side, price, 1)
    return h, quantity


def test_sizing_uses_the_sleeve_budget_and_emits_the_shared_event(monkeypatch, capsys):
    h, q = open_once(monkeypatch)
    cap = h.cfg.initial_capital / N
    assert q.as_double() == pytest.approx(int(cap * h.cfg.order_fraction / 10.0 * 10) / 10)
    event = events(capsys)[-1]
    assert event["schema"] == "algorover.runtime-event/v1" and event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG and event["context"]["current_gross_exposure"] == 0.0


def test_sizing_follows_current_equity_down(monkeypatch):
    h, q = open_once(monkeypatch, equity=50000.0)
    cap = h.cfg.initial_capital / N
    assert q.as_double() == pytest.approx(int(min(cap, 50000.0) * h.cfg.order_fraction / 10.0 * 10) / 10)


@pytest.mark.parametrize("gross,reserved", [(100000.0, 0.0), (0.0, 100000.0)])
def test_existing_or_reserved_exposure_rejects_another_opening(monkeypatch, capsys, gross, reserved):
    h, q = open_once(monkeypatch, gross=gross, reserved=reserved)
    assert q is None
    event = events(capsys)[-1]
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded" and event["strategy_slug"] == SLUG
    assert h.f._sizing_locks[str(h.sleeve.instrument_id)] == 1


@pytest.mark.skipif(N == 1, reason="needs more than one sleeve")
def test_all_sleeves_open_together_fit_inside_the_cap(monkeypatch):
    cap = preset()["strategy"]["initial_capital"] / N
    others = (N - 1) * cap * preset()["strategy"]["order_fraction"]
    _, q = open_once(monkeypatch, gross=others)
    assert q is not None


def test_equivalent_leverage_cap_is_enforced_on_current_equity(monkeypatch):
    _, q = open_once(monkeypatch, max_equivalent_leverage=0.05)
    assert q is None


def test_deterministic_rejection_locks_the_side_until_the_signal_changes(monkeypatch, capsys):
    with_snapshot(monkeypatch)
    h = Harness()
    thin = Harness.instrument(h.sleeve.instrument_id)
    thin.min_notional = 1e12
    key = str(h.sleeve.instrument_id)
    assert h.f._open(thin, h.sleeve.cash, h.sleeve.cap, 0.95, 1, 10.0, 1) is None
    assert events(capsys)[-1]["error"]["code"] == "order_size_below_minimum"
    assert h.f._open(thin, h.sleeve.cash, h.sleeve.cap, 0.95, 1, 10.0, 2) is None   # locked, no new event
    assert events(capsys) == [] and h.real.audit["sizing_locked_skips"] == 1
    h.f._sizing_signal(key, True, False)                  # same signal keeps the lock
    assert h.f._sizing_locks.get(key) == 1
    h.f._sizing_signal(key, False, True)                  # signal changed: lock released
    assert key not in h.f._sizing_locks


def test_unavailable_exposure_snapshot_rejects_without_sizing(monkeypatch, capsys):
    def broken(*a, **k):
        raise OrderSizingError(OrderSizingErrorCode.INVALID_EXPOSURE_LIMIT, "runtime exposure snapshot is unavailable")
    monkeypatch.setattr(EXEC, "account_exposure_snapshot", broken)
    h = Harness()
    assert h.f._open(h.sleeve.instrument, h.sleeve.cash, h.sleeve.cap, 0.95, 1, 10.0, 1) is None
    assert events(capsys)[-1]["error"]["code"] == "order_sizing_invalid_exposure_limit"
    with_snapshot(monkeypatch, equity=0.0)
    h2 = Harness()
    assert h2.f._open(h2.sleeve.instrument, h2.sleeve.cash, h2.sleeve.cap, 0.95, 1, 10.0, 1) is None


def test_sizing_call_passes_explicit_nonconstant_exposures():
    tree = ast.parse((PACKAGE / "execution.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    keys = {k.arg: k.value for k in calls[0].keywords}
    for name in ("current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                 "max_equivalent_leverage"):
        assert name in keys and not isinstance(keys[name], ast.Constant)


# --- entries ----------------------------------------------------------------------------------

SIDE_BUY = OrderSide.SELL if SHORT_ONLY else OrderSide.BUY
ENTRY_TS = 6 * 4 * HOUR_NS          # session bucket zero, accepted by the short-only preset


def entry_signal(h):
    if SHORT_ONLY:
        h.stream(short_entry=True)
    else:
        h.stream(long_entry=True)


def test_flat_signal_submits_one_sized_opening_order(monkeypatch):
    with_snapshot(monkeypatch)
    h = Harness()
    entry_signal(h)
    h.f._bar(h.sleeve, h.bar(ts=ENTRY_TS))
    assert len(h.submitted) == 1
    order = h.submitted[0]
    assert order.order_side == SIDE_BUY and not order.is_reduce_only
    assert h.sleeve.entry_id == order.client_order_id and h.real.audit["entry_submissions"] == 1
    if KIND == "maker":
        assert order.post_only is True and order.order_type == "LIMIT"
    else:
        assert order.order_type == "MARKET"
    budget = h.cfg.initial_capital / N * h.cfg.order_fraction
    price = order.price.as_double() if KIND == "maker" else 10.0
    assert order.quantity.as_double() * price <= budget + 1e-6
    assert order.quantity.as_double() * price >= budget * 0.99


@pytest.mark.skipif(not SHORT_ONLY, reason="session filter belongs to the short-only preset")
def test_short_only_preset_ignores_long_signals_and_closed_sessions(monkeypatch):
    with_snapshot(monkeypatch)
    h = Harness()
    h.stream(long_entry=True)
    h.f._bar(h.sleeve, h.bar(ts=ENTRY_TS))
    assert h.submitted == []
    h2 = Harness()
    h2.stream(short_entry=True)
    h2.f._bar(h2.sleeve, h2.bar(ts=2 * 4 * HOUR_NS))     # a bucket outside the allowed list
    assert h2.submitted == []


def test_open_position_blocks_a_second_opening_order(monkeypatch):
    with_snapshot(monkeypatch)
    h = Harness()
    h.position(long=not SHORT_ONLY)                         # same side as the entry signal
    entry_signal(h)
    h.f._open = lambda *a: (_ for _ in ()).throw(AssertionError("sized a second opening"))
    h.f._bar(h.sleeve, h.bar(ts=ENTRY_TS))
    assert h.submitted == []


def test_unfilled_entry_is_cancelled_after_one_bar_and_nothing_else_opens(monkeypatch):
    with_snapshot(monkeypatch)
    h = Harness()
    working = h.working("ENTRY-1", reduce_only=False)
    h.sleeve.entry_id = "ENTRY-1"
    entry_signal(h)
    h.f._bar(h.sleeve, h.bar(ts=ENTRY_TS))
    assert h.canceled == [working] and h.submitted == []


# --- exits ------------------------------------------------------------------------------------

def test_holding_limit_flattens_reduce_only_from_the_actual_position(monkeypatch):
    with_snapshot(monkeypatch)
    h = Harness()
    pos = h.position(long=True, qty="7.0")
    h.sleeve.entry_bar = h.sleeve.bars - h.cfg.max_hold + 1
    h.stream()
    h.f._bar(h.sleeve, h.bar(ts=ENTRY_TS))
    assert len(h.submitted) == 1
    close = h.submitted[0]
    assert close.is_reduce_only and close.order_side == OrderSide.SELL and close.quantity == pos.quantity
    assert h.sleeve.closing is True


def test_opposite_signal_closes_reduce_only(monkeypatch):
    with_snapshot(monkeypatch)
    h = Harness()
    h.position(long=True)
    h.sleeve.entry_bar = h.sleeve.bars
    h.stream(short_entry=True)
    h.f._bar(h.sleeve, h.bar(ts=ENTRY_TS))
    assert [(o.is_reduce_only, o.order_side) for o in h.submitted] == [(True, OrderSide.SELL)]


def test_flatten_cancels_protection_and_closes_only_once():
    h = Harness()
    h.position(long=False, qty="3.0")
    stop, take = h.working("STOP-1"), h.working("TAKE-1")
    h.sleeve.stop_id, h.sleeve.take_id = "STOP-1", "TAKE-1"
    h.f._flatten(h.sleeve)
    assert h.canceled == [stop, take]
    assert len(h.submitted) == 1 and h.submitted[0].order_side == OrderSide.BUY and h.submitted[0].is_reduce_only
    h.f._flatten(h.sleeve)                                  # the close is still working: no second close
    assert len(h.submitted) == 1


@pytest.mark.parametrize("long", [True, False])
def test_protective_orders_are_reduce_only_and_sized_from_the_position(long):
    h = Harness()
    pos = h.position(long=long, qty="5.0", avg=10.0)
    h.sleeve.entry_atr = 0.5
    h.f._protect(h.sleeve)
    stop, take = h.submitted
    assert stop.order_type == "STOP_MARKET" and take.order_type == "MARKET_IF_TOUCHED"
    assert stop.is_reduce_only and take.is_reduce_only
    assert stop.quantity == pos.quantity == take.quantity
    lo, hi = sorted((stop.trigger_price.as_double(), take.trigger_price.as_double()))
    assert lo < 10.0 < hi
    assert (stop.trigger_price.as_double() < 10.0) is long
    assert stop.order_side == (OrderSide.SELL if long else OrderSide.BUY)


def test_protective_price_rules():
    stop, take = EXEC.protective_prices(100.0, 2.0, 1.5, 3.0, 0.1, 1)
    assert (stop, take) == (pytest.approx(97.0), pytest.approx(106.0))
    stop, take = EXEC.protective_prices(100.0, 2.0, 1.5, 3.0, 0.1, -1)
    assert (stop, take) == (pytest.approx(103.0), pytest.approx(94.0))
    for bad in ((100.0, 0.0, 1.5, 3.0, 0.1, 1), (100.0, 2.0, 1.5, 3.0, 0.1, 0), (1.0, 5.0, 3.0, 3.0, 0.1, 1)):
        with pytest.raises(ValueError):
            EXEC.protective_prices(*bad)


# --- faults, guards and shutdown ----------------------------------------------------------------

def test_fault_latches_once_flattens_and_blocks_new_openings(monkeypatch):
    with_snapshot(monkeypatch)
    h = Harness()
    h.position(long=True)
    h.f._fail(h.sleeve, "boom")
    h.f._fail(h.sleeve, "again")
    assert h.sleeve.fault == "boom" and len(h.real.audit["faults"]) == 1
    assert [o.is_reduce_only for o in h.submitted] == [True]
    h2 = Harness()
    h2.f._fail(h2.sleeve, "boom")
    entry_signal(h2)
    h2.f._bar(h2.sleeve, h2.bar(ts=ENTRY_TS))
    assert h2.submitted == []


def test_entry_rejection_is_a_fault_but_post_only_cross_is_benign():
    h = Harness()
    h.sleeve.entry_id = "ENTRY-1"
    h.working("ENTRY-1", reduce_only=False)
    h.f.order_sleeves["ENTRY-1"] = h.sleeve.instrument_id
    h.f.on_order_rejected(NS(client_order_id="ENTRY-1", reason="Post-only order would match as taker"))
    assert not h.sleeve.fault and h.real.audit["post_only_rejections"] == 1
    h.f.on_order_rejected(NS(client_order_id="ENTRY-1", reason="insufficient margin"))
    assert h.sleeve.fault.startswith("order rejected")
    h2 = Harness()
    h2.sleeve.entry_id = "ENTRY-2"
    h2.f.order_sleeves["ENTRY-2"] = h2.sleeve.instrument_id
    h2.f.on_order_denied(NS(client_order_id="ENTRY-2", reason="denied by risk engine"))
    assert h2.sleeve.fault.startswith("order rejected")


def test_unexpected_protective_cancel_is_a_fault_but_our_own_cancel_is_not():
    h = Harness()
    h.position()
    h.sleeve.stop_id = "STOP-1"
    h.f.order_sleeves["STOP-1"] = h.sleeve.instrument_id
    h.sleeve.replacing.add("STOP-1")
    h.f.on_order_canceled(NS(client_order_id="STOP-1"))
    assert not h.sleeve.fault and "STOP-1" not in h.sleeve.replacing
    h.f.on_order_canceled(NS(client_order_id="STOP-1"))
    assert h.sleeve.fault == "Unexpected protective cancellation"


def test_stale_feed_with_exposure_faults_and_flat_account_does_not():
    h = Harness()
    h.sleeve.last_ns = h.now - 10 * h.cfg.bar_minutes * 60 * 10 ** 9
    h.f._guard(None)
    assert not h.sleeve.fault
    h.position()
    h.f._guard(None)
    assert h.sleeve.fault == "Stale bar feed with exposure"


def test_invalid_and_out_of_order_bars_are_faults():
    h = Harness()
    h.stream()
    h.f.on_bar(h.bar(ts=ENTRY_TS))
    h.f.on_bar(h.bar(ts=ENTRY_TS))                           # repeated timestamp
    assert h.sleeve.fault.startswith("bar: Nonmonotonic bar")
    h2 = Harness()
    h2.stream()
    bad = h2.bar(ts=ENTRY_TS)
    bad.low, bad.high = 11.0, 9.0
    h2.f.on_bar(bad)
    assert h2.sleeve.fault.startswith("bar: Invalid OHLCV")


def test_stop_cancels_flattens_and_unsubscribes():
    h = Harness()
    h.position()
    h.f.on_stop()
    assert h.unsubscribed == [s.bar_type for s in h.real.sleeves.values()]
    assert h.submitted and all(o.is_reduce_only for o in h.submitted)


# --- package contract --------------------------------------------------------------------------

def test_package_contract_and_admission_state_match_current_bytes():
    sys.path.insert(0, str(PACKAGE.parents[1] / "scripts/publishing"))
    from dataset_archive import strategy_source_sha256
    from strategy_artifacts.core import (
        directory_entries, load_exchange_compatibility, validate_manifest_v2_extensions,
        validate_package_contents, validate_translations, validate_venue_support)
    entries = directory_entries(PACKAGE)
    manifest = json.loads(entries["marketplace.json"])
    default = json.loads(entries["configs/default.json"])
    validate_package_contents(entries)
    validate_translations(manifest["translations"])
    load_exchange_compatibility(PACKAGE.name, PACKAGE)
    assert manifest["slug"] == SLUG and manifest["version"]
    assert manifest["required_order_types"] == (["LIMIT"] if KIND == "maker" else []) + [
        "MARKET", "STOP_MARKET", "MARKET_IF_TOUCHED"]
    admission = manifest.get("v2_admission")
    if admission is None:
        assert manifest["distribution"] == "none"      # admission is written at closeout
        return
    validate_manifest_v2_extensions(manifest, default, entries=entries)
    validate_venue_support(manifest, entries)
    assert admission["strategy_source_sha256"] == strategy_source_sha256(entries)
    assert admission["preset_sha256"] == hashlib.sha256(entries["configs/default.json"]).hexdigest()
    results = {check["result"] for check in admission["checks"].values()}
    if manifest["distribution"] == "none":
        assert admission["consumption_status"] == "research_only" or results == {"passed"}
    else:
        assert results == {"passed"} and admission["consumption_status"] == "publishable"
        assert manifest["benchmark"].get("run_id") and manifest["benchmark"].get("artifact_sha256")
        provenance = manifest["benchmark"]["provenance"]
        assert provenance["strategy_source_sha256"] == admission["strategy_source_sha256"]
        assert provenance["preset_sha256"] == admission["preset_sha256"]
        from repository_release.inventory import _validate_static_manifest
        from strategy_artifacts.core import validate_v2_manifest
        _validate_static_manifest(manifest, entries)
        validate_v2_manifest(manifest, entries)


def test_catalog_text_carries_no_parameter_values():
    manifest = json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    texts = [manifest["summary"], manifest["description"]]
    texts += [v for v in manifest["strategy_details"].values() if isinstance(v, str)]
    for translation in manifest["translations"].values():
        texts += [translation["summary"], translation["description"]]
    assert texts and all(not re.search(r"\d", re.sub(r"AR\(\d+\)", "", text)) for text in texts)
