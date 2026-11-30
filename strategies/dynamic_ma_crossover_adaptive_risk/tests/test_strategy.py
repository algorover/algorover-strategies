from __future__ import annotations

from collections import deque
import importlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dynamic_ma_crossover_adaptive_risk.strategy import (
    DynamicMovingAverageCrossoverTrendFollowingStrategy,
)
from strategies.dynamic_ma_crossover_adaptive_risk.strategy import (
    DynamicMovingAverageCrossoverTrendFollowingStrategyConfig,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class DynamicMovingAverageCrossoverTrendFollowingStrategyTest(unittest.TestCase):
    def test_discovery_exposes_one_strategy_and_config(self) -> None:
        descriptor = resolve_strategy(
            "dynamic_ma_crossover_adaptive_risk",
            strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertIs(descriptor.strategy_cls, DynamicMovingAverageCrossoverTrendFollowingStrategy)
        self.assertIs(
            descriptor.config_cls,
            DynamicMovingAverageCrossoverTrendFollowingStrategyConfig,
        )

    def test_fmz_defaults_are_preserved_by_explicit_config(self) -> None:
        config = DynamicMovingAverageCrossoverTrendFollowingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )

        self.assertEqual(config.fast_length, 5)
        self.assertEqual(config.slow_length, 12)
        self.assertEqual(config.take_profit_pct, 10.0)
        self.assertEqual(config.stop_loss_pct, 5.0)
        self.assertEqual(config.dynamic_take_profit_pct, 20.0)
        self.assertEqual(config.dynamic_stop_loss_pct, 2.5)

    def test_default_config_is_loadable_and_internally_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        instantiate_config_class(
            DynamicMovingAverageCrossoverTrendFollowingStrategyConfig,
            payload["strategy"],
        )

        market = payload["backtest"]["markets"][0]
        self.assertEqual(payload["strategy"]["instrument_id"], market["instrument_id"])
        self.assertEqual(payload["strategy"]["bar_type"], market["bar_type"])
        self.assertGreater(payload["strategy"]["slow_length"], payload["strategy"]["fast_length"])
        self.assertGreaterEqual(payload["strategy"]["warmup_days"], payload["strategy"]["slow_length"])

    def test_sma_and_crossovers_preserve_pine_semantics(self) -> None:
        values = deque([1.0, 2.0, 3.0], maxlen=3)
        self.assertEqual(DynamicMovingAverageCrossoverTrendFollowingStrategy._sma(values, 3), 2.0)
        self.assertTrue(
            DynamicMovingAverageCrossoverTrendFollowingStrategy._crossed_above(
                2.0,
                1.0,
                1.0,
                1.0,
            ),
        )
        self.assertFalse(
            DynamicMovingAverageCrossoverTrendFollowingStrategy._crossed_above(
                1.0,
                1.0,
                0.0,
                1.0,
            ),
        )

    def test_risk_levels_switch_to_current_close_above_entry(self) -> None:
        levels = DynamicMovingAverageCrossoverTrendFollowingStrategy._risk_levels(
            entry_price=100.0,
            close=100.0,
            take_profit_pct=10.0,
            stop_loss_pct=5.0,
            dynamic_take_profit_pct=20.0,
            dynamic_stop_loss_pct=2.5,
        )
        self.assertEqual(levels, (110.00000000000001, 95.0))

        dynamic_levels = DynamicMovingAverageCrossoverTrendFollowingStrategy._risk_levels(
            entry_price=100.0,
            close=110.0,
            take_profit_pct=10.0,
            stop_loss_pct=5.0,
            dynamic_take_profit_pct=20.0,
            dynamic_stop_loss_pct=2.5,
        )
        self.assertEqual(dynamic_levels, (132.0, 107.25))

    def test_active_bracket_detects_take_profit_or_stop_loss(self) -> None:
        self.assertTrue(
            DynamicMovingAverageCrossoverTrendFollowingStrategy._exit_touched(
                high=111.0,
                low=100.0,
                take_profit_price=110.0,
                stop_loss_price=95.0,
            ),
        )
        self.assertTrue(
            DynamicMovingAverageCrossoverTrendFollowingStrategy._exit_touched(
                high=105.0,
                low=94.0,
                take_profit_price=110.0,
                stop_loss_price=95.0,
            ),
        )
        self.assertFalse(
            DynamicMovingAverageCrossoverTrendFollowingStrategy._exit_touched(
                high=109.0,
                low=96.0,
                take_profit_price=110.0,
                stop_loss_price=95.0,
            ),
        )

    def test_marketplace_declares_a_version(self) -> None:
        marketplace = json.loads((PACKAGE_ROOT / "marketplace.json").read_text(encoding="utf-8"))
        self.assertTrue(marketplace["version"])

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            text = source.read_text(encoding="utf-8")
            self.assertTrue(text.isascii(), source)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
from types import MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest as _pytest

from strategies.dynamic_ma_crossover_adaptive_risk import strategy as _module

_Strategy = DynamicMovingAverageCrossoverTrendFollowingStrategy
_Config = DynamicMovingAverageCrossoverTrendFollowingStrategyConfig
_SLUG = _module.STRATEGY_SLUG


def _preset() -> dict:
    return json.loads((PACKAGE_ROOT / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE_ROOT / "marketplace.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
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
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    fraction = _preset()["strategy"]["order_fraction"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=50.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=50.0))
    _event(capsys)
    expected = _preset()["strategy"]["initial_capital"] * fraction / (100.0 * 2.0)
    assert float(one) == _pytest.approx(expected, abs=0.01)
    assert float(two) == _pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG == _manifest()["slug"]


@_pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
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


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((PACKAGE_ROOT / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


@_pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.9}, {"max_total_exposure_fraction": 1.5}, {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0}, {"dynamic_stop_loss_pct": 0.05}, {"fast_length": 20},
])
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _Strategy(_v3_config())
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = _manifest()
    profile = manifest["execution_profile"]
    cfg = strategy.config
    assert cfg.initial_capital == venue["starting_balance"]
    assert cfg.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= cfg.leverage
    assert cfg.max_equivalent_leverage >= cfg.leverage
    assert cfg.order_fraction <= cfg.max_total_exposure_fraction <= 1.0
    # Former fixed 1 BTC at the benchmark-window median close 63924.60 USDT.
    assert cfg.leverage * cfg.order_fraction * cfg.initial_capital == _pytest.approx(63924.60, rel=1e-3)
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}
    for d in definitions.values():
        assert d["value_type"] in {"number", "integer", "boolean", "string"}
    for name in ("stop_loss_pct", "dynamic_stop_loss_pct"):
        assert definitions[name]["constraints"]["minimum"] > 0


_BAR_TYPE = BarType.from_str(_preset()["strategy"]["bar_type"])
_INSTRUMENT = _preset()["strategy"]["instrument_id"]


def _px(value):
    return _NS(as_double=lambda: value)


def _bar(high, low, close):
    return _NS(bar_type=_BAR_TYPE, high=_px(high), low=_px(low), close=_px(close))


def _stub(*, long=False, short=False, pending=False, avg_px_open=100.0, records=True,
          averages=(100.0, 99.0), previous=(100.0, 99.0)):
    calls = []
    state = {"positions": [_NS(avg_px_open=avg_px_open)] if (long or short) and records else [],
             "pending": pending, "long": long, "short": short}
    stub = _NS(
        id="S-1", instrument=object(),
        config=_NS(**{**_preset()["strategy"], "instrument_id": _INSTRUMENT, "bar_type": _BAR_TYPE}),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _entry_reference=None, _take_profit_price=None,
        _stop_loss_price=None, _previous_fast=previous[0], _previous_slow=previous[1],
        _record_close=lambda close: averages,
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter_long=lambda close: calls.append(("enter", close)),
    )
    for name in ("_latch_exit", "_adopt_fill_reference", "_clear_position_state",
                 "_store_averages", "_exit_touched", "_crossed_above", "_risk_levels"):
        setattr(stub, name, getattr(_Strategy, name) if name.startswith(("_exit_t", "_cross", "_risk"))
                else _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def test_v3_stop_touch_latches_reduce_only_until_flat():
    stub, calls, state = _stub(long=True)
    stub._entry_reference, stub._take_profit_price, stub._stop_loss_price = 100.0, 110.0, 95.0
    _Strategy.on_bar(stub, _bar(101.0, 95.0, 96.0))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._stop_loss_price is None
    # Still pending after the position closes: no entry even on a bullish cross.
    state.update(long=False, positions=[], pending=True)
    stub._previous_fast, stub._previous_slow = 98.0, 99.0
    calls.clear()
    _Strategy.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert ("enter", 100.0) not in calls and stub._exit_pending is True
    state["pending"] = False
    stub._previous_fast, stub._previous_slow = 98.0, 99.0
    calls.clear()
    _Strategy.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 100.0)


def test_v3_long_without_bracket_state_adopts_actual_fill():
    stub, calls, _ = _stub(long=True, avg_px_open=200.0)
    _Strategy.on_bar(stub, _bar(201.0, 199.0, 200.0))
    assert calls == [] and stub._entry_reference == 200.0
    assert stub._stop_loss_price == _pytest.approx(190.0)
    missing, missing_calls, _ = _stub(long=True, records=False)
    _Strategy.on_bar(missing, _bar(101.0, 99.0, 100.0))
    assert ("close", _INSTRUMENT, True) in missing_calls and missing._exit_pending is True


def test_v3_bearish_cross_closes_reduce_only_and_short_never_entered():
    stub, calls, _ = _stub(long=True, averages=(98.0, 99.0), previous=(100.0, 99.0))
    stub._entry_reference, stub._take_profit_price, stub._stop_loss_price = 100.0, 150.0, 50.0
    _Strategy.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    short, short_calls, _ = _stub(short=True, averages=(100.0, 99.0), previous=(98.0, 99.0))
    _Strategy.on_bar(short, _bar(101.0, 99.0, 100.0))
    assert ("close", _INSTRUMENT, True) in short_calls
    assert not [c for c in short_calls if c[0] == "enter"]


def test_v3_bullish_cross_enters_only_when_flat_without_pending():
    stub, calls, _ = _stub(averages=(100.0, 99.0), previous=(98.0, 99.0))
    _Strategy.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert calls == [("enter", 100.0)]
    pending, pending_calls, _ = _stub(pending=True, averages=(100.0, 99.0), previous=(98.0, 99.0))
    _Strategy.on_bar(pending, _bar(101.0, 99.0, 100.0))
    assert pending_calls == []


class MarketplaceInstallContractTest(unittest.TestCase):
    def test_loads_when_installed_under_marketplace_slug(self) -> None:
        installed_name = "dynamic_moving_average_crossover_trend_following_strategy_with_adaptive_c06b14ff"
        class_name = "DynamicMovingAverageCrossoverTrendFollowingStrategy"
        source = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "strategies"
            shutil.copytree(
                source,
                root / installed_name,
                ignore=shutil.ignore_patterns("tests", "__pycache__", "*.pyc", ".descriptor"),
            )
            (root / "__init__.py").write_text("", encoding="utf-8")
            saved = {
                key: sys.modules.pop(key)
                for key in list(sys.modules)
                if key == "strategies" or key.startswith("strategies.")
            }
            sys.path.insert(0, str(root.parent))
            try:
                importlib.invalidate_caches()
                module = importlib.import_module(f"strategies.{installed_name}")
                strategy = getattr(module, class_name)
                self.assertEqual(strategy.__name__, class_name)
                self.assertEqual(strategy.__module__, f"strategies.{installed_name}.strategy")
            finally:
                sys.path.remove(str(root.parent))
                for key in list(sys.modules):
                    if key == "strategies" or key.startswith("strategies."):
                        del sys.modules[key]
                sys.modules.update(saved)
                importlib.invalidate_caches()


if __name__ == "__main__":
    unittest.main()
