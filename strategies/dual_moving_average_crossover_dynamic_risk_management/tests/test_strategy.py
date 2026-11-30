import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_moving_average_crossover_dynamic_risk_management import (
    DualMovingAverageCrossoverDynamicRiskManagement,
    DualMovingAverageCrossoverDynamicRiskManagementConfig,
)
from strategies.dual_moving_average_crossover_dynamic_risk_management.strategy import (
    _crossover_signal,
    _exit_prices,
)


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = DualMovingAverageCrossoverDynamicRiskManagementConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
        )
        self.assertEqual(float(config.stop_loss_percent), 1.0)
        self.assertEqual(float(config.take_profit_percent), 2.0)
        self.assertEqual(int(config.short_ma_length), 9)
        self.assertEqual(int(config.long_ma_length), 21)

    def test_crossover_direction_matches_source(self) -> None:
        self.assertEqual(_crossover_signal(99.0, 100.0, 101.0, 100.0), 1)
        self.assertEqual(_crossover_signal(101.0, 100.0, 99.0, 100.0), -1)
        self.assertEqual(_crossover_signal(100.0, 100.0, 101.0, 100.0), 1)
        self.assertEqual(_crossover_signal(100.0, 100.0, 99.0, 100.0), -1)
        self.assertEqual(_crossover_signal(101.0, 100.0, 102.0, 101.0), 0)

    def test_exit_prices_match_long_and_short_source_formulas(self) -> None:
        self.assertEqual(_exit_prices(100.0, 1.0, 2.0, is_long=True), (99.0, 102.0))
        self.assertEqual(_exit_prices(100.0, 1.0, 2.0, is_long=False), (101.0, 98.0))

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = dict(payload["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(
            strategy_values["instrument_id"],
        )
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = DualMovingAverageCrossoverDynamicRiskManagementConfig(
            **strategy_values,
        )
        self.assertLess(int(config.short_ma_length), int(config.long_ma_length))
        self.assertGreater(float(config.stop_loss_percent), 0.0)
        self.assertGreater(float(config.take_profit_percent), 0.0)
        self.assertGreaterEqual(int(config.warmup_days) * 24, int(config.long_ma_length))
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "dual_moving_average_crossover_dynamic_risk_management",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(
            descriptor.strategy_cls,
            DualMovingAverageCrossoverDynamicRiskManagement,
        )
        self.assertIs(
            descriptor.config_cls,
            DualMovingAverageCrossoverDynamicRiskManagementConfig,
        )


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.dual_moving_average_crossover_dynamic_risk_management import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
V3_CLASS = strategy_module.DualMovingAverageCrossoverDynamicRiskManagement
V3_CONFIG = strategy_module.DualMovingAverageCrossoverDynamicRiskManagementConfig
SIZING = V3_CLASS._quantity
SLUG = "dual-moving-average-crossover-dynamic-risk-management"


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


@pytest.mark.parametrize("overrides", [{"order_fraction": 1.0, "max_total_exposure_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"short_ma_length": 13, "long_ma_length": 5}])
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


from nautilus_trader.model.enums import OrderSide

V3_INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _signal_stub(*, long=False, short=False, pending=False, signal=0, entry=0.0):
    calls = []
    state = {"long": long, "short": short, "pending": pending, "signal": signal, "advanced": 0}

    def advance(close):
        state["advanced"] += 1
        return state["signal"]

    stub = SimpleNamespace(
        id="S-1", instrument=object(), signal_bar_type=V3_BAR,
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, stop_loss_percent=1.0,
                               take_profit_percent=2.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: [1] if state["long"] or state["short"] else []),
        _exit_pending=False, _deferred_entry=None,
        _entry_price=0.0, _stop_loss_price=0.0, _take_profit_price=0.0,
        _advance_signal=advance,
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)) or True,
    )
    for name in ("_latch_exit", "_is_flat", "_open", "_arm_exit_prices", "_exit_touched",
                 "_clear_exit_prices"):
        setattr(stub, name, MethodType(getattr(V3_CLASS, name), stub))
    if entry:
        stub._arm_exit_prices(entry, is_long=long)
    return stub, calls, state


def _bar(high, low, close):
    return SimpleNamespace(bar_type=V3_BAR,
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _closed(stub):
    V3_CLASS.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))


def test_v3_reversal_closes_first_and_opens_only_after_flat():
    stub, calls, state = _signal_stub(short=True, signal=1, entry=100.0)
    V3_CLASS.on_bar(stub, _bar(100.5, 99.5, 100.2))
    assert calls == [("close", V3_INSTRUMENT, True)]
    _closed(stub)
    assert not [c for c in calls if c[0] == "enter"]  # still exposed
    state["short"] = False
    state["pending"] = True
    stub._deferred_entry = (OrderSide.BUY, 100.2)
    _closed(stub)
    assert not [c for c in calls if c[0] == "enter"]  # pending order
    state["pending"] = False
    stub._deferred_entry = (OrderSide.BUY, 100.2)
    _closed(stub)
    assert calls[-1] == ("enter", OrderSide.BUY, 100.2) and stub._deferred_entry is None
    assert stub._stop_loss_price == pytest.approx(100.2 * 0.99)


def test_v3_stop_touch_latches_until_flat_and_advances_signal():
    stub, calls, state = _signal_stub(long=True, signal=-1, entry=100.0)
    V3_CLASS.on_bar(stub, _bar(100.5, 99.0, 99.2))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True and state["advanced"] == 1
    state["long"] = False
    state["pending"] = True
    V3_CLASS.on_bar(stub, _bar(100.5, 99.0, 99.2))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    assert state["advanced"] == 2
    state["pending"] = False
    V3_CLASS.on_bar(stub, _bar(100.5, 99.0, 99.2))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.SELL, 99.2)


def test_v3_short_take_profit_and_unarmed_position_close():
    stub, calls, _ = _signal_stub(short=True, entry=100.0)
    V3_CLASS.on_bar(stub, _bar(100.5, 98.5, 99.0))
    assert calls == []
    V3_CLASS.on_bar(stub, _bar(100.5, 98.0, 99.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    stub, calls, _ = _signal_stub(long=True)
    V3_CLASS.on_bar(stub, _bar(100.5, 99.5, 100.0))
    assert ("close", V3_INSTRUMENT, True) in calls


def test_v3_same_side_signal_does_not_add():
    stub, calls, _ = _signal_stub(long=True, signal=1, entry=100.0)
    V3_CLASS.on_bar(stub, _bar(100.5, 99.5, 100.0))
    assert calls == []


if __name__ == "__main__":
    unittest.main()
