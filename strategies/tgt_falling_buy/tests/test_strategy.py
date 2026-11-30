import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.tgt_falling_buy import TgtFallingBuy, TgtFallingBuyConfig
from strategies.tgt_falling_buy.strategy import (
    close_change_pct,
    has_falling_buy_signal,
    has_profitable_exit_signal,
)


class SignalTests(unittest.TestCase):
    def test_close_change_and_strict_decline_direction(self):
        self.assertAlmostEqual(close_change_pct(100.0, 94.0), -6.0)
        self.assertTrue(has_falling_buy_signal(100.0, 94.0, 5.0))
        self.assertFalse(has_falling_buy_signal(100.0, 95.0, 5.0))
        self.assertFalse(has_falling_buy_signal(100.0, 106.0, 5.0))

    def test_exit_requires_close_strictly_above_entry(self):
        self.assertTrue(has_profitable_exit_signal(94.0, 94.01))
        self.assertFalse(has_profitable_exit_signal(94.0, 94.0))
        self.assertFalse(has_profitable_exit_signal(94.0, 93.0))

    def test_invalid_previous_close_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "previous_close must be positive"):
            close_change_pct(0.0, 1.0)


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = TgtFallingBuyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
            ),
            decline_threshold_pct=5.0,
            warmup_days=1,
        )
        strategy = TgtFallingBuy(config)
        self.assertEqual(float(strategy.config.decline_threshold_pct), 5.0)
        self.assertEqual(
            strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction,
            1000.0,
        )

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = TgtFallingBuyConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            decline_threshold_pct=strategy_data["decline_threshold_pct"],
            warmup_days=strategy_data["warmup_days"],
        )
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertGreater(float(config.decline_threshold_pct), 0.0)

    def test_discovery_resolves_package(self):
        descriptor = resolve_strategy(
            "tgt_falling_buy", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, TgtFallingBuy)
        self.assertIs(descriptor.config_cls, TgtFallingBuyConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402

from strategies.tgt_falling_buy import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
Cls = strategy_module.TgtFallingBuy
CfgCls = strategy_module.TgtFallingBuyConfig


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = Cls._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    fraction = _preset()["strategy"]["order_fraction"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=10.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=10.0))
    _event(capsys)
    capital = _preset()["strategy"]["initial_capital"]
    assert float(one) == pytest.approx(capital * 1.0 * fraction / (100.0 * 2.0), abs=0.01)
    assert float(two) == pytest.approx(capital * 2.0 * fraction / (100.0 * 2.0), abs=0.01)
    assert float(two) > float(one)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == json.loads((PACKAGE / "marketplace.json").read_text())["slug"]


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
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CfgCls(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Cls(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant["venues"].values():
            assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert 0 < strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


@pytest.mark.parametrize("overrides", [
    {"max_total_exposure_fraction": 0.005}, {"max_total_exposure_fraction": 1.2},
    {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Cls(_config(**overrides))


def test_stop_loss_parameter_has_positive_minimum():
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0


def test_long_stop_loss_boundary():
    hit = strategy_module.long_stop_loss_hit
    assert hit(90.0, 100.0, 10.0)
    assert not hit(90.01, 100.0, 10.0)


def _bar_stub(*, long=True, pending=False, average=100.0, previous=100.0):
    calls = []
    state = {"long": long, "pending": pending}
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT, "bar_type": "BT"}
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(**cfg), instrument=object(),
        _exit_pending=False, _entry_price=None, _previous_close=previous,
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"]),
        _average_entry=lambda: average if state["long"] else None,
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _qty=lambda price: calls.append(("qty", price)) or None,
    )
    stub._latch_exit = MethodType(Cls._latch_exit, stub)
    return stub, calls, state


def _stub_bar(low, close):
    return SimpleNamespace(bar_type="BT", low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_stop_loss_closes_reduce_only_and_latches_until_flat():
    stub, calls, state = _bar_stub()
    Cls.on_bar(stub, _stub_bar(90.01, 95.0))
    assert calls == []
    Cls.on_bar(stub, _stub_bar(90.0, 91.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    state.update(long=False, pending=True)
    Cls.on_bar(stub, _stub_bar(80.0, 80.0))  # falling signal, but the exit is still pending
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "qty"]
    state["pending"] = False
    Cls.on_bar(stub, _stub_bar(70.0, 70.0))
    assert stub._exit_pending is False and calls[-1] == ("qty", 70.0)


def test_restart_position_is_protected_by_stop_from_average_fill():
    stub, calls, _ = _bar_stub(average=200.0, previous=185.0)
    Cls.on_bar(stub, _stub_bar(180.0, 181.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_profit_exit_uses_actual_average_fill():
    stub, calls, _ = _bar_stub(average=100.0, previous=100.0)
    Cls.on_bar(stub, _stub_bar(99.0, 100.5))
    assert calls == [("close", INSTRUMENT, True)]
