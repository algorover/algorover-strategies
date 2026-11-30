import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.ema_golden_cross_short_term import EmaGoldenCrossShortTerm
from strategies.ema_golden_cross_short_term import EmaGoldenCrossShortTermConfig
from strategies.ema_golden_cross_short_term.strategy import _decide_action
from strategies.ema_golden_cross_short_term.strategy import _crossed_over
from strategies.ema_golden_cross_short_term.strategy import _crossed_under


class EmaGoldenCrossShortTermTests(unittest.TestCase):
    def test_package_exposes_exact_strategy_classes(self):
        import strategies.ema_golden_cross_short_term as package

        exported = [getattr(package, name) for name in package.__all__]
        config_classes = [item for item in exported if issubclass(item, StrategyConfig)]
        strategy_classes = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(config_classes, [EmaGoldenCrossShortTermConfig])
        self.assertEqual(strategy_classes, [EmaGoldenCrossShortTerm])

    def test_default_config_is_a_consistent_recommended_preset(self):
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        self.assertEqual(
            payload["strategy"]["instrument_id"],
            payload["backtest"]["markets"][0]["instrument_id"],
        )
        self.assertEqual(
            payload["strategy"]["bar_type"],
            payload["backtest"]["markets"][0]["bar_type"],
        )
        self.assertEqual(payload["backtest"]["days"], 90)

    def test_crossover_helpers_match_pine_semantics(self):
        self.assertTrue(_crossed_over(10.0, 10.0, 11.0, 10.0))
        self.assertFalse(_crossed_over(10.0, 9.0, 11.0, 10.0))
        self.assertTrue(_crossed_under(10.0, 10.0, 9.0, 10.0))
        self.assertFalse(_crossed_under(9.0, 10.0, 8.0, 9.0))

    def test_strategy_constructs_with_source_defaults(self):
        config = EmaGoldenCrossShortTermConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
        )
        strategy = EmaGoldenCrossShortTerm(config)
        self.assertEqual(strategy.config.entry_fast_period, 9)
        self.assertEqual(strategy.config.exit_first_period, 100)

    def test_signal_direction_and_position_lifecycle(self):
        entry_previous = (9.0, 10.0, 101.0, 100.0)
        entry_current = (11.0, 10.0, 101.0, 100.0)
        self.assertEqual(_decide_action(False, entry_previous, entry_current), "enter_short")
        self.assertIsNone(_decide_action(True, entry_previous, entry_current))

        exit_previous = (9.0, 10.0, 101.0, 100.0)
        exit_current = (9.0, 10.0, 99.0, 100.0)
        self.assertEqual(_decide_action(True, exit_previous, exit_current), "exit_short")
        self.assertIsNone(_decide_action(False, exit_previous, exit_current))

    def test_discovery_resolves_package(self):
        descriptor = resolve_strategy(
            "ema_golden_cross_short_term", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, EmaGoldenCrossShortTerm)
        self.assertIs(descriptor.config_cls, EmaGoldenCrossShortTermConfig)

    def test_marketplace_version_is_semver(self):
        metadata_path = Path(__file__).parents[1] / "marketplace.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.assertRegex(metadata["version"], r"^\d+\.\d+\.\d+$")


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.ema_golden_cross_short_term import strategy as strategy_module
from strategies.ema_golden_cross_short_term.strategy import EmaGoldenCrossShortTerm, EmaGoldenCrossShortTermConfig

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "TEST-PERP.BINANCE"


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
        result = EmaGoldenCrossShortTerm._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _manifest()["slug"]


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
    tree = _ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return EmaGoldenCrossShortTermConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = EmaGoldenCrossShortTerm(_config())
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = _manifest()
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.07513)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0


def _market_bar(high, low, close, open_=None):
    bar_type = _BarType.from_str(_preset()["strategy"]["bar_type"])
    return SimpleNamespace(bar_type=bar_type, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close),
                           open=SimpleNamespace(as_double=lambda: close if open_ is None else open_))


def _bar_stub(*, long=False, short=False, pending=False, action_values=None,
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    previous, current = action_values or ((10.0, 10.0, 101.0, 100.0), (10.0, 10.0, 101.0, 100.0))
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=_BarType.from_str(_preset()["strategy"]["bar_type"]),
        instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=5.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _previous_values=previous,
        _update_indicators=lambda bar: current,
        _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter_short=lambda price: calls.append(("enter_short", price)),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(EmaGoldenCrossShortTerm, name), stub))
    return stub, calls, state


ENTRY = ((9.0, 10.0, 101.0, 100.0), (11.0, 10.0, 101.0, 100.0))
EXIT = ((9.0, 10.0, 101.0, 100.0), (9.0, 10.0, 99.0, 100.0))


def test_entry_signal_sizes_short_when_flat():
    stub, calls, _ = _bar_stub(action_values=ENTRY)
    EmaGoldenCrossShortTerm.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter_short", 100.0)]


def test_exit_signal_closes_short_reduce_only():
    stub, calls, _ = _bar_stub(short=True, action_values=EXIT)
    EmaGoldenCrossShortTerm.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]


def test_stop_from_actual_average_entry_latches_reduce_only_close():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0, action_values=ENTRY)
    EmaGoldenCrossShortTerm.on_bar(stub, _market_bar(104.9, 99.0, 100.0))
    assert calls == []
    EmaGoldenCrossShortTerm.on_bar(stub, _market_bar(105.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_without_recorded_state_rebuilds_stop_from_average_entry():
    # A freshly constructed strategy has no in-memory stop state; the reconciled
    # position's avg_px_open alone must protect the short.
    strategy = EmaGoldenCrossShortTerm(_config())
    assert strategy._exit_pending is False
    stub, calls, _ = _bar_stub(short=True, avg_px_open=80.0)
    assert EmaGoldenCrossShortTerm._stop_hit(stub, 84.0, 79.0, is_long=False) is True
    assert EmaGoldenCrossShortTerm._stop_hit(stub, 83.9, 79.0, is_long=False) is False


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(short=True, open_positions=[])
    EmaGoldenCrossShortTerm.on_bar(stub, _market_bar(100.5, 99.5, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, action_values=ENTRY)
    stub._exit_pending = True
    EmaGoldenCrossShortTerm.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter_short"]
    stub._has_pending_orders = lambda: False
    EmaGoldenCrossShortTerm.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter_short", 100.0)


def test_entry_never_adds_to_existing_short():
    stub, calls, _ = _bar_stub(short=True, action_values=ENTRY)
    EmaGoldenCrossShortTerm.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.2},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        EmaGoldenCrossShortTerm(_config(**overrides))
