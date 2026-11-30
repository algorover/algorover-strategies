from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy as _resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies.dynamic_atr_trailing_stop_loss_strategy import __all__
from strategies.dynamic_atr_trailing_stop_loss_strategy.strategy import AtrTrail
from strategies.dynamic_atr_trailing_stop_loss_strategy.strategy import DynamicAtrTrailingStopLossConfig
from strategies.dynamic_atr_trailing_stop_loss_strategy.strategy import TrailSignals
from strategies.dynamic_atr_trailing_stop_loss_strategy.strategy import WilderAtr
from strategies.dynamic_atr_trailing_stop_loss_strategy.strategy import evaluate_trail_crosses
from strategies.dynamic_atr_trailing_stop_loss_strategy.strategy import DynamicAtrTrailingStopLossStrategy


def resolve_strategy(name: str):
    return _resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


class IndicatorTest(unittest.TestCase):
    def test_atr_uses_simple_seed_then_wilder_updates(self) -> None:
        indicator = WilderAtr(period=3)
        indicator.update(11.0, 9.0, 10.0)
        indicator.update(13.0, 10.0, 12.0)
        self.assertIsNone(indicator.value)
        indicator.update(14.0, 11.0, 13.0)
        self.assertAlmostEqual(indicator.value or 0.0, 8.0 / 3.0)
        indicator.update(15.0, 13.0, 14.0)
        self.assertAlmostEqual(indicator.value or 0.0, 22.0 / 9.0)

    def test_trail_follows_the_recursive_pine_branches(self) -> None:
        trail = AtrTrail(period=1, multiplier=1.0)
        self.assertEqual(trail.update(11.0, 9.0, 10.0), 8.0)
        self.assertEqual(trail.update(13.0, 11.0, 12.0), 9.0)
        self.assertEqual(trail.update(12.0, 8.0, 9.0), 13.0)
        self.assertEqual(trail.update(8.0, 6.0, 7.0), 10.0)


class SignalTest(unittest.TestCase):
    def test_fast_crossover_enters_long_and_crossunder_exits(self) -> None:
        self.assertEqual(
            evaluate_trail_crosses(9.0, 10.0, 11.0, 10.0),
            TrailSignals(enter_long=True, exit_long=False),
        )
        self.assertEqual(
            evaluate_trail_crosses(11.0, 10.0, 9.0, 10.0),
            TrailSignals(enter_long=False, exit_long=True),
        )

    def test_equal_previous_values_allow_strict_current_cross(self) -> None:
        self.assertEqual(
            evaluate_trail_crosses(10.0, 10.0, 10.1, 10.0),
            TrailSignals(enter_long=True, exit_long=False),
        )
        self.assertEqual(
            evaluate_trail_crosses(10.0, 10.0, 9.9, 10.0),
            TrailSignals(enter_long=False, exit_long=True),
        )

    def test_missing_history_or_no_cross_has_no_signal(self) -> None:
        self.assertEqual(
            evaluate_trail_crosses(None, None, 11.0, 10.0),
            TrailSignals(enter_long=False, exit_long=False),
        )
        self.assertEqual(
            evaluate_trail_crosses(11.0, 10.0, 12.0, 10.0),
            TrailSignals(enter_long=False, exit_long=False),
        )


class ConfigTest(unittest.TestCase):
    def test_explicit_config_preserves_fmz_source_defaults(self) -> None:
        config = DynamicAtrTrailingStopLossConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(config.fast_period, 5)
        self.assertEqual(config.fast_multiplier, 0.5)
        self.assertEqual(config.slow_period, 10)
        self.assertEqual(config.slow_multiplier, 3.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        config = DynamicAtrTrailingStopLossConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            fast_period=strategy["fast_period"],
            fast_multiplier=strategy["fast_multiplier"],
            slow_period=strategy["slow_period"],
            slow_multiplier=strategy["slow_multiplier"],
            warmup_days=strategy["warmup_days"],
            trade_start_ns=strategy["trade_start_ns"],
            stop_loss_pct=strategy["stop_loss_pct"],
            initial_capital=strategy["initial_capital"],
            leverage=strategy["leverage"],
            order_fraction=strategy["order_fraction"],
            max_equivalent_leverage=strategy["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy["max_total_exposure_fraction"],
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, config.slow_period)


class PackageTest(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        self.assertEqual(
            __all__,
            ["DynamicAtrTrailingStopLossConfig", "DynamicAtrTrailingStopLossStrategy"],
        )

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy("dynamic_atr_trailing_stop_loss_strategy")
        self.assertEqual(resolved.strategy_cls.__name__, "DynamicAtrTrailingStopLossStrategy")
        self.assertEqual(resolved.config_cls.__name__, "DynamicAtrTrailingStopLossConfig")


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.dynamic_atr_trailing_stop_loss_strategy import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
V3_INSTRUMENT = "ETHUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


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
        result = DynamicAtrTrailingStopLossStrategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "dynamic-atr-trailing-stop-loss-strategy"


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


def _bar_stub(*, long=False, short=False, pending=False, signals=TrailSignals(False, False),
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    store = {"positions": positions if open_positions is None else open_positions}
    trail = SimpleNamespace(update=lambda high, low, close: 1.0)
    stub = SimpleNamespace(
        id="S-1", instrument=object(), fast_trail=trail, slow_trail=trail,
        _previous_fast=None, _previous_slow=None, _exit_pending=False,
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: store["positions"]),
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_long_entry=lambda price: calls.append(("enter", price)),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(DynamicAtrTrailingStopLossStrategy, name), stub))
    return stub, calls, signals


def _run(stub, signals, high, low, close):
    bar = SimpleNamespace(high=SimpleNamespace(as_double=lambda: high),
                          low=SimpleNamespace(as_double=lambda: low),
                          close=SimpleNamespace(as_double=lambda: close))
    with patch.object(strategy_module, "evaluate_trail_crosses", return_value=signals):
        DynamicAtrTrailingStopLossStrategy._process_bar(stub, bar, allow_orders=True)


def test_crossover_enters_only_when_flat_and_not_pending():
    stub, calls, sig = _bar_stub(signals=TrailSignals(True, False))
    _run(stub, sig, 101.0, 99.0, 100.0)
    assert calls == [("enter", 100.0)]
    stub2, calls2, sig2 = _bar_stub(pending=True, signals=TrailSignals(True, False))
    _run(stub2, sig2, 101.0, 99.0, 100.0)
    stub3, calls3, sig3 = _bar_stub(long=True, signals=TrailSignals(True, False))
    _run(stub3, sig3, 101.0, 99.0, 100.0)
    assert calls2 == [] and calls3 == []


def test_crossunder_closes_long_reduce_only():
    stub, calls, sig = _bar_stub(long=True, signals=TrailSignals(False, True))
    _run(stub, sig, 101.0, 99.0, 100.0)
    assert calls == [("close", V3_INSTRUMENT, True)]


def test_stop_loss_at_exact_boundary_cancels_closes_and_latches():
    stub, calls, sig = _bar_stub(long=True, avg_px_open=100.0)
    _run(stub, sig, 101.0, 90.01, 95.0)
    assert calls == []
    _run(stub, sig, 101.0, 90.0, 95.0)
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_unexpected_short_or_unrecorded_position_is_closed():
    stub, calls, sig = _bar_stub(short=True)
    _run(stub, sig, 101.0, 99.0, 100.0)
    stub2, calls2, sig2 = _bar_stub(long=True, open_positions=[])
    _run(stub2, sig2, 101.0, 99.0, 100.0)
    assert ("close", V3_INSTRUMENT, True) in calls and ("close", V3_INSTRUMENT, True) in calls2


def test_exit_latch_blocks_entry_until_flat_without_pending():
    stub, calls, sig = _bar_stub(pending=True, signals=TrailSignals(True, False))
    stub._exit_pending = True
    _run(stub, sig, 101.0, 99.0, 100.0)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    _run(stub, sig, 101.0, 99.0, 100.0)
    assert stub._exit_pending is False and calls[-1] == ("enter", 100.0)


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DynamicAtrTrailingStopLossConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.003},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"max_total_exposure_fraction": 1.5},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DynamicAtrTrailingStopLossStrategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DynamicAtrTrailingStopLossStrategy(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
