from __future__ import annotations

import json
import unittest
from collections import deque
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy as _core_resolve_strategy
from strategies.rsi_bollinger_bands_fusion_ltc.strategy import RsiBollingerBandsFusionLtcConfig
from strategies.rsi_bollinger_bands_fusion_ltc.strategy import bollinger_bands
from strategies.rsi_bollinger_bands_fusion_ltc.strategy import source_entry_signal


def resolve_strategy(name: str):
    return _core_resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


class SourceBehaviorTest(unittest.TestCase):
    def test_explicit_config_preserves_source_defaults(self) -> None:
        config = RsiBollingerBandsFusionLtcConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL",
            rsi_length=5,
            oversold=20.0,
            overbought=80.0,
            bollinger_length=60,
            bollinger_multiplier=2.0,
            warmup_days=1,
            trade_start_ns=1,
        )
        self.assertEqual(config.rsi_length, 5)
        self.assertEqual(config.oversold, 20.0)
        self.assertEqual(config.overbought, 80.0)
        self.assertEqual(config.bollinger_length, 60)
        self.assertEqual(config.bollinger_multiplier, 2.0)

    def test_bollinger_uses_population_standard_deviation(self) -> None:
        basis, upper, lower = bollinger_bands(deque([1.0, 2.0, 3.0]), 2.0)
        self.assertEqual(basis, 2.0)
        self.assertAlmostEqual(upper, 3.632993161855452)
        self.assertAlmostEqual(lower, 0.36700683814454793)

    def test_long_requires_both_upward_crossovers(self) -> None:
        values = {
            "previous_rsi": 20.0,
            "rsi": 20.1,
            "previous_close": 90.0,
            "close": 91.0,
            "previous_lower": 90.0,
            "lower": 90.5,
            "previous_upper": 110.0,
            "upper": 110.5,
            "oversold": 20.0,
            "overbought": 80.0,
        }
        self.assertEqual(source_entry_signal(**values), 1)
        self.assertEqual(source_entry_signal(**(values | {"rsi": 20.0})), 0)
        self.assertEqual(source_entry_signal(**(values | {"close": 90.5})), 0)

    def test_short_requires_both_downward_crossovers(self) -> None:
        values = {
            "previous_rsi": 80.0,
            "rsi": 79.9,
            "previous_close": 110.0,
            "close": 109.0,
            "previous_lower": 90.0,
            "lower": 89.5,
            "previous_upper": 110.0,
            "upper": 109.5,
            "oversold": 20.0,
            "overbought": 80.0,
        }
        self.assertEqual(source_entry_signal(**values), -1)
        self.assertEqual(source_entry_signal(**(values | {"rsi": 80.0})), 0)
        self.assertEqual(source_entry_signal(**(values | {"close": 109.5})), 0)


class PackageContractTest(unittest.TestCase):
    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        config = RsiBollingerBandsFusionLtcConfig(**payload["strategy"])
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))
        self.assertGreater(payload["backtest"]["days"], 0)

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy("rsi_bollinger_bands_fusion_ltc")
        self.assertIsNotNone(resolved)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.rsi_bollinger_bands_fusion_ltc import strategy as _module
from strategies.rsi_bollinger_bands_fusion_ltc.strategy import RsiBollingerBandsFusionLtcStrategy as _Strategy
from strategies.rsi_bollinger_bands_fusion_ltc.strategy import RsiBollingerBandsFusionLtcConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]


def _v3_preset(name: str = "default") -> dict:
    return _json.loads((_PACKAGE / f"configs/{name}.json").read_text())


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
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "rsi-bollinger-bands-fusion-ltc"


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


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.01},
    {'max_total_exposure_fraction': 1.5},
    {'stop_loss_pct': 0.05},
    {'stop_loss_pct': 100.0},
])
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
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- V3 order-path behaviour --------------------------------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTRUMENT = "X.BINANCE"


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, bind=(), **attrs):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg, quantity=_NS(as_double=lambda: 1.0))]
             if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT, "bar_type": "BT"})
    stub = _NS(
        id="S-1", config=cfg, instrument=_NS(multiplier=1.0), signal_bar_type="BT",
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"],
                      is_flat=lambda i: not (state["long"] or state["short"])),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False, _deferred_entry=None, **attrs,
    )
    stub._enter = lambda side, price=None, *a: calls.append(("enter", side)) or True
    for name in bind:
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _flat(state):
    state.update(long=False, short=False, positions=[])


def _vbar(high=101.0, low=99.0, close=100.0, open_=100.0, ts=10):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=ts)


def _closed_event():
    return _NS(instrument_id=_INSTRUMENT)


from collections import deque as _deque

_BIND = ("_process_bar", "_latch_exit", "_average_entry", "_risk_exit_hit", "_has_pending", "_flip",
         "on_position_closed", "_is_flat", "_submit_market_target", "_current_side",
         "_risk_exit_in_progress")


def _fstub(**kw):
    stub, calls, state = _stub(bind=_BIND, _previous_rsi=50.0, _previous_close=100.0,
                               _previous_upper=110.0, _previous_lower=90.0, **kw)
    stub.config.bollinger_length = 2
    stub.config.bollinger_multiplier = 2.0
    stub._opens = _deque([100.0], maxlen=2)
    stub.rsi = _NS(update_raw=lambda c: None, initialized=True, value=0.5)
    return stub, calls, state


def _run(stub, target=0, bar=None):
    with _patch.object(_module, "source_entry_signal", return_value=target):
        stub._process_bar(bar or _vbar(), allow_orders=True)


def test_flat_signal_enters_and_same_side_does_not_add():
    stub, calls, _ = _fstub()
    _run(stub, 1)
    assert calls == [("enter", _Side.BUY)]
    stub, calls, _ = _fstub(long=True)
    _run(stub, 1)
    assert calls == []


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _fstub(short=True)
    _run(stub, 1)
    assert calls == [("close", True)] and stub._deferred_entry[0] == _Side.BUY
    stub.on_position_closed(_closed_event())  # still short in cache -> no entry
    assert ("enter", _Side.BUY) not in calls
    stub._deferred_entry = (_Side.BUY, 100.0)
    _flat(state)
    stub.on_position_closed(_closed_event())
    assert calls[-1] == ("enter", _Side.BUY)


def test_stop_loss_from_actual_fill_latches_reduce_only_close():
    stub, calls, state = _fstub(long=True, avg=100.0)
    _run(stub, 0, _vbar(low=95.01))
    assert calls == []
    _run(stub, -1, _vbar(low=95.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(state)
    state["pending"] = True
    _run(stub, -1)
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, -1)
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.SELL)


def test_short_stop_loss():
    stub, calls, _ = _fstub(short=True, avg=100.0)
    _run(stub, 0, _vbar(high=105.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _fstub(long=True, record=False)
    _run(stub)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_with_record_uses_avg_px_open_stop():
    stub, calls, _ = _fstub(long=True, avg=200.0)
    _run(stub, 0, _vbar(high=201.0, low=190.5, close=195.0))
    assert calls == []
    _run(stub, 0, _vbar(high=201.0, low=190.0, close=195.0))
    assert calls == [("cancel",), ("close", True)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _fstub(pending=True)
    _run(stub, 1)
    assert calls == []


def test_order_fraction_maps_fixed_one_eth_at_median_close():
    cfg = _v3_preset()["strategy"]
    assert cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"] == pytest.approx(1860.175, rel=1e-6)
