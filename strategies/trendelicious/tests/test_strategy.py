import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.trendelicious import Trendelicious, TrendeliciousConfig
from strategies.trendelicious.strategy import TrendeliciousSignal


PACKAGE_DIR = Path(__file__).resolve().parents[1]


class TrendeliciousTests(unittest.TestCase):
    def test_fmz_source_defaults_construct(self):
        config = TrendeliciousConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL"),
            length=30,
            price_source="hl2",
            aggressive_mode=False,
        )
        strategy = Trendelicious(config)
        self.assertEqual(strategy.config.length, 30)
        self.assertEqual(strategy.config.price_source, "hl2")
        self.assertFalse(strategy.config.aggressive_mode)

    def test_signal_changes_from_short_to_long_and_back(self):
        signal = TrendeliciousSignal(length=2, price_source="close", aggressive_mode=False)
        states = [signal.update(price, price, price, price)[1] for price in range(1, 8)]
        self.assertFalse(states[0])
        self.assertTrue(states[-1])

        states = [signal.update(price, price, price, price)[1] for price in range(7, 0, -1)]
        self.assertFalse(states[-1])

    def test_aggressive_mode_reacts_to_flat_midpoint_breakout(self):
        signal = TrendeliciousSignal(length=5, price_source="close", aggressive_mode=True)
        for price in (1.5, 1.0, 3.0, 1.5, 1.5):
            signal.update(price, price, price, price)
        midpoint, is_uptrend = signal.update(2.5, 2.5, 2.5, 2.5)
        self.assertEqual(midpoint, 2.0)
        self.assertTrue(is_uptrend)

    def test_default_preset_is_loadable_and_consistent(self):
        preset = json.loads((PACKAGE_DIR / "configs" / "default.json").read_text())
        strategy_values = preset["strategy"]
        config = TrendeliciousConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            length=strategy_values["length"],
            price_source=strategy_values["price_source"],
            aggressive_mode=strategy_values["aggressive_mode"],
            order_fraction=strategy_values["order_fraction"],
            warmup_days=strategy_values["warmup_days"],
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertTrue(market["bar_type"].startswith(f"{market['instrument_id']}-"))

    def test_marketplace_version_and_discovery(self):
        manifest = json.loads((PACKAGE_DIR / "marketplace.json").read_text())
        self.assertTrue(manifest["version"])
        descriptor = resolve_strategy(
            "trendelicious", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.config_cls, TrendeliciousConfig)
        self.assertIs(descriptor.strategy_cls, Trendelicious)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.trendelicious import strategy as _module
from strategies.trendelicious.strategy import Trendelicious as _Strategy
from strategies.trendelicious.strategy import TrendeliciousConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "trendelicious"


def _v3_preset() -> dict:
    return _json.loads((_PACKAGE / "configs/default.json").read_text())


def _v3_config(**overrides):
    from nautilus_trader.model.data import BarType
    from nautilus_trader.model.identifiers import InstrumentId

    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        kwargs = {"gross": cap}
    elif kind == "reservation":
        kwargs = {"reserved": cap}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [{"order_fraction": 1.0, "max_total_exposure_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _Strategy(_v3_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Source sizing mapping.
    c = strategy.config
    assert c.leverage * c.order_fraction == pytest.approx(0.95)
    assert c.order_fraction <= c.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ["stop_loss_pct"]:
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- exits, latch, restart and reversal behaviour --------------------------------

_INSTR = "X-PERP.BINANCE"


def _mbar(high=101.0, low=99.0, close=100.0, open_=None, volume=1.0, ts=10**18):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type=_v3_config().bar_type, high=f(high), low=f(low), close=f(close),
               open=f(close if open_ is None else open_), volume=f(volume), ts_event=ts)


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, methods=(), cfg=None,
          **extra):
    calls = []
    live = {"long": long, "short": short, "pending": pending,
            "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _v3_config()
    ns = _NS(**{k: getattr(full, k) for k in full.__struct_fields__})
    ns.instrument_id = _INSTR
    for key, value in (cfg or {}).items():
        setattr(ns, key, value)
    stub = _NS(
        id="S-1", signal_bar_type=full.bar_type, instrument=object(), config=ns,
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"],
                      is_flat=lambda i: not (live["long"] or live["short"])),
        cache=_NS(positions_open=lambda **kw: live["positions"],
                  orders_open=lambda **kw: [1] if live["pending"] else [],
                  orders_inflight=lambda **kw: []),
        _exit_pending=False, _deferred_entry=None,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda *a, **k: (calls.append(("enter", next((x for x in a if isinstance(x, _Side)), _Side.BUY))), True)[1],
    )
    for key, value in extra.items():
        setattr(stub, key, value)
    for name in ("_has_pending", "_latch_exit", "_is_flat", "_fill_price", "_loss_hit", "_stage",
                 "on_position_closed", *methods):
        if hasattr(_Strategy, name):
            setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _closed():
    return _NS(instrument_id=_INSTR)


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def _s(signal=None, **kw):
    stub, calls, live = _stub(**kw)
    stub.signal = signal
    stub._update_signal = lambda *a, **k: (None, stub.signal)
    return stub, calls, live


def _sbar():
    return _mbar(high=100.1, low=99.9, close=100.0)


def test_flat_signal_enters():
    stub, calls, _ = _s(signal=True)
    _Strategy.on_bar(stub, _sbar())
    assert calls == [("enter", _Side.BUY)]


def test_short_signal_when_flat_enters_short():
    stub, calls, _ = _s(signal=False)
    _Strategy.on_bar(stub, _sbar())
    assert calls == [("enter", _Side.SELL)]


def test_same_side_signal_does_not_add():
    stub, calls, _ = _s(signal=True, long=True)
    _Strategy.on_bar(stub, _sbar())
    assert not _entries(calls)


def test_pending_order_blocks_entry():
    stub, calls, _ = _s(signal=True, pending=True)
    _Strategy.on_bar(stub, _sbar())
    assert not _entries(calls)


def test_long_stop_from_actual_fill_latches_reduce_only_close():
    stop = _v3_preset()["strategy"]["stop_loss_pct"]
    stub, calls, live = _s(signal=True, long=True)
    _Strategy.on_bar(stub, _mbar(high=100.1, low=100.0 - stop + 0.01, close=100.0))
    assert calls == []
    stub.signal = True
    _Strategy.on_bar(stub, _mbar(high=100.1, low=100.0 - stop, close=100.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    _Strategy.on_bar(stub, _sbar())
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    _Strategy.on_bar(stub, _sbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_stop_at_exact_boundary():
    stop = _v3_preset()["strategy"]["stop_loss_pct"]
    stub, calls, _ = _s(signal=False, short=True)
    _Strategy.on_bar(stub, _mbar(high=100.0 + stop - 0.01, low=99.9, close=100.0))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=100.0 + stop, low=99.9, close=100.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_rebuilds_stop_from_avg_px_open():
    stop = _v3_preset()["strategy"]["stop_loss_pct"]
    stub, calls, _ = _s(signal=True, long=True, avg=200.0)
    _Strategy.on_bar(stub, _mbar(high=200.1, low=200.0 - 2 * stop + 0.02, close=200.0))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=200.1, low=200.0 - 2 * stop, close=200.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _s(signal=True, long=True, record=False)
    _Strategy.on_bar(stub, _sbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live = _s(signal=True, short=True)
    _Strategy.on_bar(stub, _sbar())
    assert calls == [("close", True)]
    assert stub._deferred_entry[0] == _Side.BUY
    _Strategy.on_position_closed(stub, _closed())  # still short in cache -> no entry
    assert not _entries(calls)
    stub._deferred_entry = (_Side.BUY, 100.0)
    _flat(live)
    live["pending"] = True
    _Strategy.on_position_closed(stub, _closed())  # flat but an order is pending -> no entry
    assert not _entries(calls)
    live["pending"] = False
    stub._deferred_entry = (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, _closed())
    assert calls[-1] == ("enter", _Side.BUY)

if __name__ == "__main__":
    unittest.main()
