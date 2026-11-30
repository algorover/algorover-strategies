from __future__ import annotations

import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.dual_rsi_differential as strategy_package
from strategies.dual_rsi_differential.strategy import DualRsiDifferentialStrategyConfig
from strategies.dual_rsi_differential.strategy import differential_signal
from strategies.dual_rsi_differential.strategy import risk_exit_triggered
from strategies.dual_rsi_differential.strategy import DualRsiDifferentialStrategy
from strategies.dual_rsi_differential import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
Strategy = DualRsiDifferentialStrategy
CONFIG_CLS = DualRsiDifferentialStrategyConfig
SIZE_METHOD = "_qty"
SLUG = "dual-rsi-differential"
# Legacy fixed 1 ETH at the benchmark-window median close 1860.175 on 100000 USDT,
# rounded to the preset order_fraction precision (10 x 0.00186018).
LEGACY_NOTIONAL = 0.0186018
STOP_PARAM = "hard_stop_loss_pct"
INVALID = [
    {"order_fraction": 0.01},
    {"max_total_exposure_fraction": 1.5},
    {"hard_stop_loss_pct": 0.05},
    {"hard_stop_loss_pct": 100.0},
    {"length_short": 42},
]


class SourceDefaultsTest(unittest.TestCase):
    def test_explicit_source_defaults_are_representable(self) -> None:
        config = DualRsiDifferentialStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            length_short=21,
            length_long=42,
            rsi_diff_level=5.0,
            trade_direction="Both",
            use_hold_days=True,
            hold_days=5,
            tpsl_condition="None",
            take_profit_pct=15.0,
            stop_loss_pct=10.0,
        )
        self.assertEqual(config.length_short, 21)
        self.assertEqual(config.length_long, 42)
        self.assertEqual(config.hold_days, 5)
        self.assertEqual(config.tpsl_condition, "None")

    def test_source_signal_direction_and_strict_thresholds(self) -> None:
        self.assertEqual(differential_signal(60.1, 55.0, 5.0), 1)
        self.assertEqual(differential_signal(44.9, 50.0, 5.0), -1)
        self.assertEqual(differential_signal(55.0, 50.0, 5.0), 0)
        self.assertEqual(differential_signal(45.0, 50.0, 5.0), 0)

    def test_long_and_short_percentage_risk_levels(self) -> None:
        self.assertTrue(
            risk_exit_triggered(
                side=1,
                reference_price=100.0,
                high=115.0,
                low=99.0,
                condition="TP",
                take_profit_pct=15.0,
                stop_loss_pct=10.0,
            )
        )
        self.assertTrue(
            risk_exit_triggered(
                side=-1,
                reference_price=100.0,
                high=101.0,
                low=85.0,
                condition="TP",
                take_profit_pct=15.0,
                stop_loss_pct=10.0,
            )
        )
        self.assertFalse(
            risk_exit_triggered(
                side=1,
                reference_price=100.0,
                high=200.0,
                low=1.0,
                condition="None",
                take_profit_pct=15.0,
                stop_loss_pct=10.0,
            )
        )


class RecommendedPresetTest(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        strategy = document["strategy"]
        config = DualRsiDifferentialStrategyConfig(
            **{
                **strategy,
                "instrument_id": InstrumentId.from_str(strategy["instrument_id"]),
                "bar_type": BarType.from_str(strategy["bar_type"]),
            }
        )
        market = document["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.length_short, config.length_long)
        self.assertGreaterEqual(config.warmup_days, config.length_long)


class PackageExportsTest(unittest.TestCase):
    def test_package_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        exported = [getattr(strategy_package, name) for name in strategy_package.__all__]
        config_types = [
            item
            for item in exported
            if isinstance(item, type) and issubclass(item, StrategyConfig)
        ]
        strategy_types = [
            item
            for item in exported
            if isinstance(item, type) and issubclass(item, Strategy)
        ]
        self.assertEqual(len(config_types), 1)
        self.assertEqual(len(strategy_types), 1)
        self.assertEqual(
            set(strategy_package.__all__),
            {"DualRsiDifferentialStrategy", "DualRsiDifferentialStrategyConfig"},
        )




# --- Strategy Refactor V3 contract -------------------------------------------------
# Requires module globals: PACKAGE, Strategy, CONFIG_CLS, strategy_module, SIZE_METHOD,
# SLUG, LEGACY_NOTIONAL (leverage x order_fraction of the legacy preset), INVALID
# (list of invalid config overrides) and STOP_PARAM (stop parameter name).


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text(encoding="utf-8"))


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
        result = getattr(Strategy, SIZE_METHOD)(stub, 100.0)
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
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.02)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    if kind == "position":
        kwargs = {"gross": cfg.initial_capital * cfg.max_equivalent_leverage}
    elif kind == "reservation":
        kwargs = {"reserved": cfg.initial_capital * cfg.max_equivalent_leverage}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CONFIG_CLS(**cfg)


def test_invalid_config_rejected():
    for overrides in INVALID:
        with pytest.raises(ValueError):
            Strategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Strategy(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(LEGACY_NOTIONAL)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions[STOP_PARAM]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def test_legacy_quantity_mapping_is_exact():
    cfg = _preset()["strategy"]
    assert "quantity" not in cfg
    assert cfg["leverage"] * cfg["order_fraction"] == pytest.approx(1860.175 / 100000.0, rel=1e-5)


def _bar(high, low, close, ts=10):
    return SimpleNamespace(high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close), ts_event=ts)


def _rsi(value):
    return SimpleNamespace(update_raw=lambda close: None, initialized=True, value=value)


def _stub(*, side=0, signal=0, pending=False, avg_px_open=100.0, open_positions=None,
          tpsl="None"):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if side else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending}
    short, long = {1: (0.6, 0.5), -1: (0.4, 0.5), 0: (0.5, 0.5)}[signal]
    stub = SimpleNamespace(
        id="S-1",
        config=SimpleNamespace(instrument_id=INSTRUMENT, hard_stop_loss_pct=10.0,
                               rsi_diff_level=5.0, trade_direction="Both",
                               use_hold_days=True, hold_days=5, tpsl_condition=tpsl,
                               take_profit_pct=15.0, stop_loss_pct=10.0),
        rsi_short=_rsi(short), rsi_long=_rsi(long),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _last_long_signal_ns=None, _last_short_signal_ns=None,
        _exit_reference_price=None, _exit_pending=False, _deferred_entry=None,
        _current_side=lambda: side,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda target, price: calls.append(("enter", target, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_close_position", "_permitted_target",
                 "_source_exit_required", "_risk_exit_required"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _stub(side=-1, signal=1)
    Strategy._process_bar(stub, _bar(102.0, 98.0, 101.0), allow_orders=True)
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (1, 101.0)
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]  # still exposed
    stub._deferred_entry = (1, 101.0)
    state["positions"] = []
    state["pending"] = True
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]  # pending order
    stub._deferred_entry = (1, 101.0)
    state["pending"] = False
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", 1, 101.0)


def test_flat_signal_enters_once():
    stub, calls, _ = _stub(side=0, signal=-1)
    Strategy._process_bar(stub, _bar(101.0, 99.0, 100.0), allow_orders=True)
    assert calls == [("enter", -1, 100.0)]


def test_hard_stop_cancels_and_closes_reduce_only_and_latches():
    stub, calls, _ = _stub(side=1, signal=-1, avg_px_open=100.0)
    Strategy._process_bar(stub, _bar(101.0, 90.0, 95.0), allow_orders=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_hard_stop_boundary_uses_actual_average_entry():
    stub, calls, _ = _stub(side=-1, avg_px_open=100.0)
    Strategy._process_bar(stub, _bar(109.99, 99.0, 105.0), allow_orders=True)
    assert not [c for c in calls if c[0] == "cancel"]
    Strategy._process_bar(stub, _bar(110.0, 99.0, 105.0), allow_orders=True)
    assert ("cancel", INSTRUMENT) in calls and stub._exit_pending is True


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _stub(side=1, open_positions=[])
    Strategy._process_bar(stub, _bar(101.0, 99.0, 100.0), allow_orders=True)
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(side=0, signal=1, pending=True)
    stub._exit_pending = True
    Strategy._process_bar(stub, _bar(101.0, 99.0, 100.0), allow_orders=True)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    Strategy._process_bar(stub, _bar(101.0, 99.0, 100.0), allow_orders=True)
    assert stub._exit_pending is False and calls[-1] == ("enter", 1, 100.0)


def test_source_exits_are_reduce_only():
    stub, calls, _ = _stub(side=1, signal=0, tpsl="TP")
    stub._exit_reference_price = 100.0
    Strategy._process_bar(stub, _bar(116.0, 99.0, 110.0), allow_orders=True)
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._exit_reference_price is None
