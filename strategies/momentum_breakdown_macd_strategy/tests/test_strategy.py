from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy as _core_resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import momentum_breakdown_macd_strategy as strategy_package
from strategies.momentum_breakdown_macd_strategy.strategy import MomentumBreakdownMacdConfig
from strategies.momentum_breakdown_macd_strategy.strategy import fmz_signal


def resolve_strategy(name: str):
    return _core_resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


class SignalRulesTest(unittest.TestCase):
    def test_cross_over_enters_only_when_flat(self) -> None:
        self.assertEqual(fmz_signal(-0.1, 0.2, False), "ENTER_LONG")
        self.assertEqual(fmz_signal(0.0, 0.2, False), "ENTER_LONG")
        self.assertIsNone(fmz_signal(-0.1, 0.2, True))

    def test_cross_under_exits_only_when_long(self) -> None:
        self.assertEqual(fmz_signal(0.1, -0.2, True), "EXIT_LONG")
        self.assertEqual(fmz_signal(0.0, -0.2, True), "EXIT_LONG")
        self.assertIsNone(fmz_signal(0.1, -0.2, False))

    def test_non_crossing_values_do_nothing(self) -> None:
        self.assertIsNone(fmz_signal(None, 0.2, False))
        self.assertIsNone(fmz_signal(0.1, 0.2, False))
        self.assertIsNone(fmz_signal(-0.1, -0.2, True))
        self.assertIsNone(fmz_signal(0.0, 0.0, False))


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = MomentumBreakdownMacdConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_length=12,
            slow_length=26,
            momentum_length=10,
            signal_length=14,
            sma_source=False,
            sma_signal=False,
            warmup_days=40,
        )
        self.assertEqual(
            (
                config.fast_length,
                config.slow_length,
                config.momentum_length,
                config.signal_length,
                config.sma_source,
                config.sma_signal,
            ),
            (12, 26, 10, 14, False, False),
        )

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = MomentumBreakdownMacdConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_length, config.slow_length)
        self.assertGreaterEqual(config.warmup_days, config.slow_length)
        self.assertGreaterEqual(config.warmup_days, config.momentum_length)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("momentum_breakdown_macd_strategy")
        self.assertEqual(descriptor.strategy_cls.__name__, "MomentumBreakdownMacd")
        self.assertEqual(descriptor.config_cls.__name__, "MomentumBreakdownMacdConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["MomentumBreakdownMacd", "MomentumBreakdownMacdConfig"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "momentum-breakdown-macd-strategy")
        self.assertRegex(payload["version"], r"^\d+\.\d+\.\d+$")


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.momentum_breakdown_macd_strategy import strategy as _module
from strategies.momentum_breakdown_macd_strategy.strategy import MomentumBreakdownMacd as _Strategy
from strategies.momentum_breakdown_macd_strategy.strategy import MomentumBreakdownMacdConfig as _Config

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
    assert event["strategy_slug"] == "momentum-breakdown-macd-strategy"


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
    {'order_fraction': 0.5},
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
    # Source sizing mapping.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.372035)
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


# --- long-only exits and latch ------------------------------------------------------

from types import MethodType as _MethodType

_INSTRUMENT = "X.BINANCE"


def _long_stub(*, long=False, avg=100.0, record=True, pending=False):
    calls = []
    state = {"long": long, "pending": pending,
             "positions": [_NS(avg_px_open=avg)] if long and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT,
                 "bar_type": "BT"})
    stub = _NS(
        id="S-1", config=cfg, instrument=object(),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: False),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False,
    )
    stub._submit_entry = lambda price: calls.append(("enter",))
    for name in ("on_bar", "_risk_gate", "_is_long", "_risk_exit_hit", "_latch_exit", "_is_flat",
                 "_has_pending_orders", "_act"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _vbar(high=101.0, low=99.0, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close))


def _run(stub, action, bar=None):
    def process(b, trade):
        if trade and not stub._has_pending_orders():
            stub._act(action, 100.0)
    stub._process_bar = process
    stub.on_bar(bar or _vbar())


def test_flat_enter_signal_enters():
    stub, calls, _ = _long_stub()
    _run(stub, "ENTER_LONG")
    assert calls == [("enter",)]


def test_exit_signal_closes_reduce_only_without_latch():
    stub, calls, _ = _long_stub(long=True)
    _run(stub, "EXIT_LONG")
    assert calls == [("close", True)] and not stub._exit_pending


def test_stop_loss_from_actual_fill_latches_reduce_only_close():
    stub, calls, state = _long_stub(long=True, avg=100.0)
    _run(stub, None, _vbar(low=90.01))
    assert calls == []
    _run(stub, "ENTER_LONG", _vbar(low=90.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, positions=[], pending=True)
    _run(stub, "ENTER_LONG")
    assert stub._exit_pending and ("enter",) not in calls
    state["pending"] = False
    _run(stub, "ENTER_LONG")
    assert not stub._exit_pending and calls[-1] == ("enter",)


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _long_stub(long=True, record=False)
    _run(stub, None)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_with_record_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _long_stub(long=True, avg=200.0)
    _run(stub, None, _vbar(high=201.0, low=180.5, close=199.0))
    assert calls == []
    _run(stub, None, _vbar(high=201.0, low=180.0, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _long_stub(pending=True)
    _run(stub, "ENTER_LONG")
    assert calls == []
