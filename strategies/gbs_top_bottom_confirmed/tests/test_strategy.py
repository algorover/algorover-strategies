from __future__ import annotations

import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.gbs_top_bottom_confirmed.strategy import GbsTopBottomConfirmed
from strategies.gbs_top_bottom_confirmed.strategy import GbsTopBottomConfirmedConfig
from strategies.gbs_top_bottom_confirmed.strategy import _SignalState


class SignalStateTests(unittest.TestCase):
    def test_latest_confirmed_high_drives_breakout_entry(self) -> None:
        state = _SignalState()

        self.assertEqual(state.update(9.0, 10.0, 7.0), (False, False))
        self.assertEqual(state.update(10.0, 12.0, 8.0), (False, False))
        self.assertEqual(state.update(10.0, 11.0, 7.5), (False, False))
        self.assertEqual(state.entry_high, 12.0)
        self.assertEqual(state.update(11.0, 12.5, 8.0), (True, False))

    def test_latest_confirmed_low_drives_breakdown_exit(self) -> None:
        state = _SignalState()

        self.assertEqual(state.update(10.0, 12.0, 9.0), (False, False))
        self.assertEqual(state.update(9.0, 11.0, 7.0), (False, False))
        self.assertEqual(state.update(9.0, 10.0, 8.0), (False, False))
        self.assertEqual(state.exit_low, 7.0)
        self.assertEqual(state.update(8.0, 9.0, 6.5), (False, True))

    def test_open_must_start_on_the_source_side_of_each_level(self) -> None:
        state = _SignalState()
        state.entry_high = 12.0
        state.exit_low = 7.0

        self.assertEqual(state.update(12.0, 13.0, 8.0), (False, False))
        self.assertEqual(state.update(7.0, 11.0, 6.0), (False, False))


class PackageTests(unittest.TestCase):
    def test_default_config_constructs(self) -> None:
        config = GbsTopBottomConfirmedConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )

        self.assertEqual(config.order_fraction, 0.6394)
        self.assertEqual(config.warmup_days, 3)
        self.assertIsInstance(GbsTopBottomConfirmed(config), GbsTopBottomConfirmed)

    def test_local_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "gbs_top_bottom_confirmed",
            strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertIs(descriptor.strategy_cls, GbsTopBottomConfirmed)
        self.assertIs(descriptor.config_cls, GbsTopBottomConfirmedConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.gbs_top_bottom_confirmed import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
V3_CLASS = strategy_module.GbsTopBottomConfirmed
V3_CONFIG = strategy_module.GbsTopBottomConfirmedConfig
SIZING = V3_CLASS._qty
SLUG = "gbs-top-bottom-confirmed"


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = SIZING(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    capital = _preset()["strategy"]["initial_capital"]
    fraction = _preset()["strategy"]["order_fraction"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = capital * 1.0 * fraction / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG == _manifest()["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    order = cfg.initial_capital * cfg.max_equivalent_leverage
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    # At least one live order, and enough that one more order breaches the cap.
    existing = max(order, cap - order + 1.0)
    if kind == "position":
        kwargs = {"gross": existing}
    elif kind == "reservation":
        kwargs = {"reserved": existing}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return V3_CONFIG(**cfg)


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.8}, {"max_total_exposure_fraction": 1.5, "order_fraction": 0.6}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        V3_CLASS(_v3_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = V3_CLASS(_v3_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for block in [preset["backtest"], *preset["backtest"].get("venue_variants", {}).values()]:
        for venue in block["venues"].values():
            assert strategy.config.initial_capital == venue["starting_balance"]
            assert strategy.config.leverage == venue["default_leverage"]
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    assert {d["value_type"] for d in definitions.values()} <= {"number", "integer", "boolean", "string"}
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


V3_BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
V3_NO_SIGNAL = (False, False)
V3_ENTRY_SIGNAL = (True, False)


def V3_PATCH(stub, signals, calls):
    stub._update_signals = lambda bar: signals
    stub._enter_long = lambda price: calls.append(("enter", price))


def test_v3_preset_maps_fixed_quantity_at_benchmark_median_price():
    cfg = _preset()["strategy"]
    # 1.0 BTC x median BTCUSDT daily close 63939.3 (2026-05-22..2026-08-20) / 100000.
    assert cfg["order_fraction"] == pytest.approx(1.0 * 63939.3 / 100000.0, abs=1e-4)


V3_INSTRUMENT = "ETHUSDT-PERP.BINANCE"


def _v3_bar(high, low, close):
    return SimpleNamespace(bar_type=V3_BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _v3_stub(*, long=False, pending=False, signals=None, avg_px_open=100.0, record=True):
    calls = []
    live = {"long": long, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=V3_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: live["long"], is_net_short=lambda i: False),
        cache=SimpleNamespace(positions_open=lambda **kw: [SimpleNamespace(avg_px_open=avg_px_open)]
                              if live["long"] and record else []),
        _exit_pending=False,
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        submit_order=lambda order: calls.append(("submit", order)),
    )
    V3_PATCH(stub, signals, calls)
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(V3_CLASS, name), stub))
    return stub, calls, live


def test_v3_stop_loss_boundary_scaled_and_latched():
    stub, calls, _ = _v3_stub(long=True, signals=V3_NO_SIGNAL)
    V3_CLASS.on_bar(stub, _v3_bar(101.0, 90.01, 95.0))
    assert calls == []
    V3_CLASS.on_bar(stub, _v3_bar(101.0, 90.0, 95.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_v3_restart_without_state_rebuilds_stop_from_average_fill():
    # A fresh instance holds no entry state: the stop comes from the cached avg_px_open.
    stub, calls, _ = _v3_stub(long=True, signals=V3_NO_SIGNAL, avg_px_open=200.0)
    V3_CLASS.on_bar(stub, _v3_bar(201.0, 180.01, 190.0))
    assert calls == []
    V3_CLASS.on_bar(stub, _v3_bar(201.0, 180.0, 190.0))
    assert ("close", V3_INSTRUMENT, True) in calls


def test_v3_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _v3_stub(long=True, signals=V3_NO_SIGNAL, record=False)
    V3_CLASS.on_bar(stub, _v3_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_v3_exit_latch_blocks_entry_until_flat_without_pending():
    stub, calls, live = _v3_stub(long=True, signals=V3_ENTRY_SIGNAL)
    V3_CLASS.on_bar(stub, _v3_bar(101.0, 80.0, 85.0))
    live["long"] = False
    live["pending"] = True
    V3_CLASS.on_bar(stub, _v3_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    live["pending"] = False
    V3_CLASS.on_bar(stub, _v3_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False
    assert [c for c in calls if c[0] == "enter"]


if __name__ == "__main__":
    unittest.main()
