from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.sma_rolling_trendline import __all__
from strategies.sma_rolling_trendline.strategy import SmaRollingTrendline
from strategies.sma_rolling_trendline.strategy import SmaRollingTrendlineConfig
from strategies.sma_rolling_trendline.strategy import rolling_trendline
from strategies.sma_rolling_trendline.strategy import source_signals


class SourceDefaultTest(unittest.TestCase):
    def test_explicit_config_preserves_fmz_defaults(self) -> None:
        config = SmaRollingTrendlineConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.sma_period, 14)
        self.assertEqual(config.trendline_window, 20)


class SignalTest(unittest.TestCase):
    def test_trendline_matches_pine_oldest_index_evaluation(self) -> None:
        self.assertAlmostEqual(rolling_trendline([1.0, 3.0, 5.0, 7.0]), 1.0)

    def test_entry_preserves_source_comparison_directions(self) -> None:
        self.assertEqual(source_signals(11.0, 10.0, 12.0), (True, False))
        self.assertEqual(source_signals(13.0, 10.0, 12.0), (False, False))

    def test_exit_preserves_source_comparison_directions(self) -> None:
        self.assertEqual(source_signals(9.0, 10.0, 8.0), (False, True))
        self.assertEqual(source_signals(7.0, 10.0, 8.0), (False, False))

    def test_strict_comparisons_do_not_signal_on_equality(self) -> None:
        self.assertEqual(source_signals(10.0, 10.0, 12.0), (False, False))
        self.assertEqual(source_signals(12.0, 10.0, 12.0), (False, False))


class PackageContractTest(unittest.TestCase):
    def test_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        self.assertEqual(__all__, ["SmaRollingTrendline", "SmaRollingTrendlineConfig"])
        self.assertTrue(issubclass(SmaRollingTrendlineConfig, StrategyConfig))
        self.assertTrue(issubclass(SmaRollingTrendline, Strategy))

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]
        self.assertEqual(strategy["instrument_id"], market["instrument_id"])
        self.assertEqual(strategy["bar_type"], market["bar_type"])
        self.assertGreaterEqual(strategy["trendline_window"], 2)
        SmaRollingTrendlineConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            **{
                key: value
                for key, value in strategy.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )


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
from nautilus_trader.model.objects import Quantity  # noqa: E402

from strategies.sma_rolling_trendline import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
V3_CLASS = strategy_module.SmaRollingTrendline
V3_CONFIG = strategy_module.SmaRollingTrendlineConfig


def _v3_preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _v3_manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


def _v3_config(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return V3_CONFIG(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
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
        result = V3_CLASS._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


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
    assert event["strategy_slug"] == "sma-rolling-trendline" == _v3_manifest()["slug"]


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


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.0001}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}, {"max_total_exposure_fraction": 1.5}, {"trendline_window": 1}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        V3_CLASS(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = V3_CLASS(_v3_config())
    manifest = _v3_manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name, definition in definitions.items():
        if "stop" in name or "loss" in name:
            assert definition["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- behaviour harness: real strategy state, stubbed engine surfaces --------------


def _harness(signals, *, long=False, short=False, avg=100.0, positions=None, pending=False,
             **overrides):
    real = V3_CLASS(_v3_config(**overrides))
    held = long or short
    state = {
        "long": long, "short": short, "pending": pending,
        "positions": ([SimpleNamespace(avg_px_open=avg, quantity=Quantity.from_str("2.00"))]
                      if held else []) if positions is None else positions,
    }
    calls = []
    stub = SimpleNamespace(**vars(real))
    stub.config = real.config
    stub.id = "S-1"
    stub.instrument = SimpleNamespace(multiplier=1.0,
                                      make_qty=lambda raw, round_down=True: Quantity.from_str(f"{raw:.2f}"))
    stub.log = SimpleNamespace(error=lambda *a, **k: None, warning=lambda *a, **k: None,
                               info=lambda *a, **k: None)
    stub.portfolio = SimpleNamespace(is_net_long=lambda i: state["long"],
                                     is_net_short=lambda i: state["short"])
    stub.cache = SimpleNamespace(
        positions_open=lambda **kw: state["positions"],
        orders_open=lambda **kw: [object()] if state["pending"] else [],
        orders_inflight=lambda **kw: [],
    )
    stub.cancel_all_orders = lambda i: calls.append(("cancel",))
    stub.close_all_positions = lambda i, reduce_only=False: calls.append(("close", reduce_only))
    stub.order_factory = SimpleNamespace(market=lambda **kw: kw)
    stub.submit_order = lambda order: calls.append(("submit", order))
    for name, fn in vars(V3_CLASS).items():
        if name.startswith("__") or not callable(fn) or isinstance(fn, (staticmethod, classmethod, type)):
            continue
        setattr(stub, name, MethodType(fn, stub))
    stub._advance = lambda *a, **k: signals
    stub._enter = lambda *a, **k: calls.append(("enter",) + a)
    return stub, calls, state


def _mbar(high, low, close, open_=None):
    def val(x):
        return SimpleNamespace(as_double=lambda: x)
    return SimpleNamespace(
        bar_type=_v3_config().bar_type, open=val(close if open_ is None else open_),
        high=val(high), low=val(low), close=val(close), volume=Quantity.from_str("1000"),
    )


def _flat(state):
    state["long"] = state["short"] = False
    state["positions"] = []


def _enters(calls):
    return [c for c in calls if c[0] == "enter"]

_base_harness = _harness


def _harness(signals, **kwargs):
    stub, calls, state = _base_harness(signals, **kwargs)
    stub._signals = lambda: signals
    stub._enter_long = lambda *a, **k: calls.append(("enter",) + a)
    return stub, calls, state


NONE = None
LONG = (True, False)
EXIT = (False, True)


def test_entry_when_flat_and_no_entry_while_pending_or_held():
    stub, calls, _ = _harness(LONG)
    V3_CLASS.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    assert _enters(calls) == [("enter", 100.0)]
    stub, calls, _ = _harness(LONG, pending=True)
    V3_CLASS.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    stub2, calls2, _ = _harness(LONG, long=True)
    V3_CLASS.on_bar(stub2, _mbar(101.0, 99.0, 100.0))
    assert not _enters(calls) and not _enters(calls2)


def test_upper_band_exit_closes_reduce_only():
    stub, calls, _ = _harness(EXIT, long=True)
    V3_CLASS.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    assert calls == [("close", True)]


def test_stop_loss_from_actual_average_entry_latches_until_flat():
    stub, calls, state = _harness(LONG, long=True, avg=100.0)
    V3_CLASS.on_bar(stub, _mbar(101.0, 90.01, 95.0))
    assert calls == []
    V3_CLASS.on_bar(stub, _mbar(101.0, 90.0, 95.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending is True
    _flat(state)
    state["pending"] = True
    V3_CLASS.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not _enters(calls)
    state["pending"] = False
    V3_CLASS.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and _enters(calls) == [("enter", 100.0)]


def test_restart_with_open_position_rebuilds_stop_from_average_entry():
    # Fresh strategy state (no in-memory entry data) still enforces the stop from avg_px_open.
    stub, calls, _ = _harness(NONE, long=True, avg=200.0)
    V3_CLASS.on_bar(stub, _mbar(201.0, 180.0, 185.0))
    assert calls == [("cancel",), ("close", True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _harness(NONE, long=True, positions=[])
    V3_CLASS.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    assert ("close", True) in calls and not _enters(calls)


if __name__ == "__main__":
    unittest.main()
