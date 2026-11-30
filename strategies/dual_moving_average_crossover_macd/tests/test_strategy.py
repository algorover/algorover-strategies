from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import dual_moving_average_crossover_macd as strategy_package
from strategies.dual_moving_average_crossover_macd.strategy import DualMovingAverageCrossoverMacdConfig
from strategies.dual_moving_average_crossover_macd.strategy import exit_signal
from strategies.dual_moving_average_crossover_macd.strategy import fmz_signal


class SignalRulesTest(unittest.TestCase):
    def test_long_requires_below_zero_cross_and_trend_filter(self) -> None:
        self.assertEqual(fmz_signal(-2.0, -1.0, -0.5, -1.0, 101.0, 100.0), "LONG")
        self.assertIsNone(fmz_signal(-2.0, -1.0, -0.5, -1.0, 99.0, 100.0))
        self.assertIsNone(fmz_signal(-0.5, -1.0, 1.0, 0.5, 101.0, 100.0))

    def test_short_requires_above_zero_cross_and_trend_filter(self) -> None:
        self.assertEqual(fmz_signal(2.0, 1.0, 0.5, 1.0, 99.0, 100.0), "SHORT")
        self.assertIsNone(fmz_signal(2.0, 1.0, 0.5, 1.0, 101.0, 100.0))
        self.assertIsNone(fmz_signal(0.5, 1.0, -1.0, -0.5, 99.0, 100.0))

    def test_long_and_short_protective_levels_match_fmz_defaults(self) -> None:
        self.assertEqual(exit_signal("LONG", 100.0, 101.0, 98.0, 2.0, 2.0, 2.0), "STOP")
        self.assertEqual(exit_signal("LONG", 100.0, 102.0, 99.0, 2.0, 2.0, 2.0), "TAKE_PROFIT")
        self.assertEqual(exit_signal("SHORT", 100.0, 102.0, 99.0, 2.0, 2.0, 2.0), "STOP")
        self.assertEqual(exit_signal("SHORT", 100.0, 101.0, 98.0, 2.0, 2.0, 2.0), "TAKE_PROFIT")


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = DualMovingAverageCrossoverMacdConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            fast_length=12,
            slow_length=26,
            signal_length=9,
            sma_source=False,
            sma_signal=False,
            trend_length=200,
            short_take_profit_pct=2.0,
            long_take_profit_pct=2.0,
            stop_loss_pct=2.0,
            warmup_days=10,
        )
        self.assertEqual((config.fast_length, config.slow_length, config.signal_length), (12, 26, 9))
        self.assertEqual(config.trend_length, 200)
        self.assertEqual(
            (config.short_take_profit_pct, config.long_take_profit_pct, config.stop_loss_pct),
            (2.0, 2.0, 2.0),
        )

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = DualMovingAverageCrossoverMacdConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_length, config.slow_length)
        self.assertGreaterEqual(config.warmup_days * 24, config.trend_length)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "dual_moving_average_crossover_macd",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(descriptor.strategy_cls.__name__, "DualMovingAverageCrossoverMacd")
        self.assertEqual(descriptor.config_cls.__name__, "DualMovingAverageCrossoverMacdConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["DualMovingAverageCrossoverMacd", "DualMovingAverageCrossoverMacdConfig"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "dual-moving-average-crossover-macd")


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.dual_moving_average_crossover_macd import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
V3_CLASS = strategy_module.DualMovingAverageCrossoverMacd
V3_CONFIG = strategy_module.DualMovingAverageCrossoverMacdConfig
SIZING = V3_CLASS._quantity
SLUG = "dual-moving-average-crossover-macd"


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


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.02}, {"max_total_exposure_fraction": 1.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}, {"fast_length": 30}])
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


def _signal_stub(*, long=False, short=False, pending=False, direction=None, entry=None):
    calls = []
    state = {"long": long, "short": short, "pending": pending}
    config = SimpleNamespace(instrument_id=V3_INSTRUMENT, bar_type="B", stop_loss_pct=2.0,
                             long_take_profit_pct=2.0, short_take_profit_pct=2.0)
    stub = SimpleNamespace(
        id="S-1", instrument=object(), config=config,
        macd=SimpleNamespace(update_raw=lambda c: None, initialized=True, line=1.0,
                             signal=SimpleNamespace(value=0.5)),
        trend_average=SimpleNamespace(update_raw=lambda c: None, initialized=True, value=100.0),
        previous_macd=0.0, previous_signal=0.0, entry_price=entry,
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: [1] if state["long"] or state["short"] else []),
        _exit_pending=False, _deferred_entry=None,
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda d, price: calls.append(("enter", d, price)) or True,
    )
    for name in ("_latch_exit", "_is_flat", "_open", "_position"):
        setattr(stub, name, MethodType(getattr(V3_CLASS, name), stub))
    return stub, calls, state


def _bar(high, low, close):
    return SimpleNamespace(high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _run(stub, bar, direction=None):
    with patch.object(strategy_module, "fmz_signal", return_value=direction):
        V3_CLASS._process_bar(stub, bar, trade=True)


def _closed(stub):
    V3_CLASS.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))


def test_v3_reversal_is_close_then_open_not_double_size():
    stub, calls, state = _signal_stub(short=True, entry=100.0)
    _run(stub, _bar(100.5, 99.5, 100.2), "LONG")
    assert calls == [("close", V3_INSTRUMENT, True)]
    _closed(stub)
    assert not [c for c in calls if c[0] == "enter"]  # still exposed
    state["short"] = False
    state["pending"] = True
    stub._deferred_entry = ("LONG", 100.2)
    _closed(stub)
    assert not [c for c in calls if c[0] == "enter"]  # pending order
    state["pending"] = False
    stub._deferred_entry = ("LONG", 100.2)
    _closed(stub)
    assert calls[-1] == ("enter", "LONG", 100.2) and stub.entry_price == 100.2


def test_v3_stop_touch_latches_until_flat_without_entry():
    stub, calls, state = _signal_stub(long=True, entry=100.0)
    _run(stub, _bar(100.5, 98.0, 98.5), "SHORT")
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True and stub.entry_price is None
    state["long"] = False
    state["pending"] = True
    _run(stub, _bar(100.5, 98.0, 98.5), "SHORT")
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, _bar(100.5, 98.0, 98.5), "SHORT")
    assert stub._exit_pending is False and calls[-1] == ("enter", "SHORT", 98.5)


def test_v3_short_stop_and_unarmed_position_close():
    stub, calls, _ = _signal_stub(short=True, entry=100.0)
    _run(stub, _bar(101.9, 98.1, 100.0))
    assert calls == []
    _run(stub, _bar(102.0, 99.0, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    stub, calls, _ = _signal_stub(long=True, entry=None)
    _run(stub, _bar(100.5, 99.5, 100.0))
    assert ("close", V3_INSTRUMENT, True) in calls


def test_v3_same_side_signal_does_not_add():
    stub, calls, _ = _signal_stub(long=True, entry=100.0)
    _run(stub, _bar(100.5, 99.5, 100.0), "LONG")
    assert calls == []


if __name__ == "__main__":
    unittest.main()
