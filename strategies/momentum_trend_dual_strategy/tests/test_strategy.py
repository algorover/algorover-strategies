from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.momentum_trend_dual_strategy import __all__
from strategies.momentum_trend_dual_strategy.strategy import MomentumTrendDualStrategy
from strategies.momentum_trend_dual_strategy.strategy import MomentumTrendDualStrategyConfig
from strategies.momentum_trend_dual_strategy.strategy import SourceBollingerBands
from strategies.momentum_trend_dual_strategy.strategy import entry_direction


class SourceIndicatorTest(unittest.TestCase):
    def test_bollinger_uses_population_deviation(self) -> None:
        indicator = SourceBollingerBands(length=3, standard_deviations=2.0)
        for value in (1.0, 2.0, 3.0):
            indicator.update(value)
        deviation = (2.0 / 3.0) ** 0.5
        self.assertAlmostEqual(indicator.lower or 0.0, 2.0 - 2.0 * deviation)
        self.assertAlmostEqual(indicator.upper or 0.0, 2.0 + 2.0 * deviation)


class SourceSignalTest(unittest.TestCase):
    def setUp(self) -> None:
        self.values = {
            "previous_close": 95.0,
            "close": 97.0,
            "previous_lower": 96.0,
            "lower": 96.5,
            "previous_upper": 104.0,
            "upper": 104.5,
            "previous_rsi": 44.0,
            "rsi": 46.0,
            "rsi_oversold": 45.0,
            "rsi_overbought": 55.0,
        }

    def test_long_requires_simultaneous_upward_crosses(self) -> None:
        self.assertEqual(entry_direction(**self.values), 1)
        self.assertEqual(entry_direction(**(self.values | {"previous_rsi": 46.0})), 0)
        self.assertEqual(entry_direction(**(self.values | {"previous_close": 97.0})), 0)

    def test_short_requires_simultaneous_downward_crosses(self) -> None:
        values = self.values | {
            "previous_close": 105.0,
            "close": 103.0,
            "previous_rsi": 56.0,
            "rsi": 54.0,
        }
        self.assertEqual(entry_direction(**values), -1)
        self.assertEqual(entry_direction(**(values | {"previous_rsi": 54.0})), 0)
        self.assertEqual(entry_direction(**(values | {"previous_close": 103.0})), 0)

    def test_crosses_preserve_pine_equality_boundary(self) -> None:
        values = self.values | {
            "previous_close": 96.0,
            "previous_lower": 96.0,
            "previous_rsi": 45.0,
        }
        self.assertEqual(entry_direction(**values), 1)


class PackageContractTest(unittest.TestCase):
    def test_package_exports_exactly_one_concrete_pair(self) -> None:
        self.assertEqual(
            __all__,
            ["MomentumTrendDualStrategyConfig", "MomentumTrendDualStrategy"],
        )
        self.assertTrue(issubclass(MomentumTrendDualStrategyConfig, StrategyConfig))
        self.assertTrue(issubclass(MomentumTrendDualStrategy, Strategy))

    def test_config_preserves_source_numeric_defaults(self) -> None:
        config = MomentumTrendDualStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.rsi_length, 16)
        self.assertEqual(config.rsi_value_range, 45.0)
        self.assertEqual(config.bb_length, 20)
        self.assertEqual(config.standard_deviations, 2.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        preset = json.loads((package_dir / "configs/default.json").read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]
        config = MomentumTrendDualStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            rsi_length=strategy_values["rsi_length"],
            rsi_value_range=strategy_values["rsi_value_range"],
            bb_length=strategy_values["bb_length"],
            standard_deviations=strategy_values["standard_deviations"],
            warmup_days=strategy_values["warmup_days"],
            trade_start_ns=strategy_values["trade_start_ns"],
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(config.instrument_id, InstrumentId.from_str(market["instrument_id"]))
        self.assertEqual(config.bar_type, BarType.from_str(market["bar_type"]))
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)

    def test_marketplace_keeps_assigned_version(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        metadata = json.loads((package_dir / "marketplace.json").read_text(encoding="utf-8"))
        self.assertRegex(metadata["version"], r"^\d+\.\d+\.\d+$")


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.momentum_trend_dual_strategy import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
Cls = strategy_module.MomentumTrendDualStrategy
CfgCls = strategy_module.MomentumTrendDualStrategyConfig


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *args, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = Cls._qty(stub, 100.0, *args)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=5.0, max_equivalent_leverage=10.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=10.0, max_equivalent_leverage=10.0))
    _event(capsys)
    assert one == pytest.approx(100000.0 * 5.0 * 0.001860175 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(100000.0 * 10.0 * 0.001860175 / (100.0 * 2.0), abs=0.01)
    assert two > one
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "momentum-trend-dual-strategy"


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


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.003},
    {"max_total_exposure_fraction": 1.2},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Cls(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Cls(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    # Legacy 1 ETH at the 2026-05-22..2026-08-20 median daily close 1860.175.
    notional = strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction
    assert notional == pytest.approx(1860.175)
    assert notional >= 20.0  # venue minimum notional
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ("stop_loss_pct",):
        assert definitions[name]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


def _bar_stub(*, side=0, pending=False, avg_px_open=100.0, positions=None):
    calls = []
    state = {"side": side, "pending": pending,
             "positions": ([SimpleNamespace(avg_px_open=avg_px_open)] if side else [])
             if positions is None else positions}
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT}
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(**cfg),
        bollinger=SimpleNamespace(update=lambda v: calls.append(("signal",)), initialized=True,
                                  lower=90.0, upper=110.0),
        rsi=SimpleNamespace(update_raw=lambda v: None, initialized=True, value=0.5),
        _previous_close=100.0, _previous_lower=90.0, _previous_upper=110.0, _previous_rsi=50.0,
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _current_side=lambda: state["side"],
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda target, price: calls.append(("enter", target, price)),
    )
    for name in ("_latch_exit", "_average_entry", "_submit_market_target"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    return stub, calls, state


def _bar(high, low, close):
    return SimpleNamespace(high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _run(stub, bar, direction=0):
    with patch.object(strategy_module, "entry_direction", return_value=direction):
        Cls._process_bar(stub, bar, allow_orders=True)


def _orders(calls):
    return [c for c in calls if c[0] != "signal"]


def test_flat_signal_enters_through_sizing_path():
    stub, calls, _ = _bar_stub()
    _run(stub, _bar(100.5, 99.5, 100.0), direction=-1)
    assert _orders(calls) == [("enter", -1, 100.0)]


def test_same_side_signal_does_not_add():
    stub, calls, _ = _bar_stub(side=1)
    _run(stub, _bar(100.5, 99.5, 100.0), direction=1)
    assert _orders(calls) == []


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(side=1)
    _run(stub, _bar(100.5, 99.5, 100.0), direction=-1)
    assert _orders(calls) == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (-1, 100.0)
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (-1, 100.0)
    state.update(side=0, pending=True)
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (-1, 100.0)
    state["pending"] = False
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", -1, 100.0)


def test_stop_touch_closes_reduce_only_and_latches_until_flat():
    stub, calls, state = _bar_stub(side=1, avg_px_open=100.0)
    _run(stub, _bar(100.0, 90.01, 95.0))
    assert _orders(calls) == []
    _run(stub, _bar(100.0, 90.0, 95.0), direction=-1)
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None
    state.update(side=0, positions=[], pending=True)
    _run(stub, _bar(96.0, 95.0, 95.5), direction=1)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, _bar(96.0, 95.0, 95.5), direction=1)
    assert stub._exit_pending is False and calls[-1] == ("enter", 1, 95.5)


def test_short_stop_uses_scaled_boundary_and_signal_state_advances():
    stub, calls, _ = _bar_stub(side=-1, avg_px_open=100.0)
    _run(stub, _bar(109.99, 100.0, 105.0))
    assert _orders(calls) == []
    _run(stub, _bar(110.0, 100.0, 105.0))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert calls.count(("signal",)) == 2


def test_restart_without_position_record_is_closed():
    stub, calls, _ = _bar_stub(side=1, positions=[])
    _run(stub, _bar(100.5, 99.5, 100.0))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
