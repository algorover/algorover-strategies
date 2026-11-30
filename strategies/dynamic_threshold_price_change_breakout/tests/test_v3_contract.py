"""Strategy Refactor V3 managed-sizing contract tests."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.dynamic_threshold_price_change_breakout import strategy as module
from strategies.dynamic_threshold_price_change_breakout.strategy import DynamicThresholdPriceChangeBreakout, DynamicThresholdPriceChangeBreakoutConfig

PACKAGE = Path(__file__).resolve().parents[1]


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())["strategy"]


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


def _sizing_strategy(**overrides):
    cfg = {**_preset(), **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(strategy, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or strategy.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = DynamicThresholdPriceChangeBreakout._qty(strategy, 100.0)
    reader.assert_called_once_with(strategy.portfolio, strategy.cache,
                                   [strategy.config.instrument_id], fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


@pytest.mark.parametrize("leverage", [1.0, 2.0])
def test_approval_linear_in_leverage_with_contract_multiplier(leverage, capsys):
    strategy = _sizing_strategy(leverage=leverage, max_equivalent_leverage=leverage)
    c = strategy.config
    quantity = _size(strategy)
    expected = c.initial_capital * leverage * c.order_fraction / (100.0 * 2.0)
    assert float(quantity) == pytest.approx(expected, abs=0.01)
    event = _event(capsys)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "dynamic-threshold-price-change-breakout-06f5952d" == _manifest()["slug"]
    assert event["context"]["target_notional"] == pytest.approx(
        c.initial_capital * leverage * c.order_fraction)


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_rejects_excess_exposure(kind, capsys):
    strategy = _sizing_strategy()
    c = strategy.config
    cap = c.initial_capital * c.max_equivalent_leverage
    kwargs = {"position": {"gross": cap}, "reservation": {"reserved": cap}}[kind]
    assert _size(strategy, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    reads = [n for n in ast.walk(tree) if isinstance(n, ast.Attribute)
             and n.attr in {"balance_total", "balance_free", "account_for_venue"}]
    assert reads == []


def test_invalid_envelope_config_rejected():
    preset = _preset()
    with pytest.raises(ValueError):
        DynamicThresholdPriceChangeBreakout(DynamicThresholdPriceChangeBreakoutConfig.parse(json.dumps({**preset, "order_fraction": 0.9,
                                              "max_total_exposure_fraction": 0.5})))
    with pytest.raises(ValueError):
        DynamicThresholdPriceChangeBreakout(DynamicThresholdPriceChangeBreakoutConfig.parse(json.dumps({**preset, "max_total_exposure_fraction": 1.5})))


def test_preset_loads_and_manifest_declares_v3_contract():
    preset = _preset()
    config = DynamicThresholdPriceChangeBreakoutConfig.parse(json.dumps(preset))
    DynamicThresholdPriceChangeBreakout(config)
    manifest = _manifest()
    definitions = {item["name"]: item for item in manifest["parameter_definitions"]}
    assert definitions.keys() == preset.keys()
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"]
    assert definitions["max_total_exposure_fraction"]["role"] == "strategy_private"
    assert definitions["max_total_exposure_fraction"]["editable"] is False
    profile = manifest["execution_profile"]
    assert profile["default_leverage"] == profile["required_leverage"] == preset["leverage"]
    assert profile["maximum_supported_leverage"] >= preset["leverage"]
    document = json.loads((PACKAGE / "configs/default.json").read_text())
    for venue in document["backtest"]["venues"].values():
        assert venue["starting_balance"] == preset["initial_capital"]
        assert venue["default_leverage"] == preset["leverage"]
    assert 0 < preset["order_fraction"] <= preset["max_total_exposure_fraction"] <= 1.0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(text) <= 256 for text in manifest["limitations"] + manifest["capabilities"])


from unittest.mock import Mock  # noqa: E402

from strategies.dynamic_threshold_price_change_breakout.strategy import _PriceChangeSnapshot  # noqa: E402

Strategy = DynamicThresholdPriceChangeBreakout


def _bar_strategy(state, snapshot, *, long_stop=None, source_position=None):
    from types import MethodType
    calls = []
    strategy = SimpleNamespace(
        config=SimpleNamespace(instrument_id="TEST", bar_type="BAR", change_threshold=0.05),
        instrument=object(), id="S", _exit_pending=False,
        _long_stop=long_stop, _source_position=source_position,
        _update_signal=lambda bar: snapshot,
        portfolio=SimpleNamespace(is_net_long=lambda ident: state["long"],
                                  is_flat=lambda ident: not state["long"]),
        _has_pending_order=lambda: state.get("pending", False),
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        _submit_long_entry=Mock(return_value=True),
        cache=SimpleNamespace(positions_open=lambda **kw: (
            [SimpleNamespace(avg_px_open=100.0)] if state["long"] and not state.get("orphan") else [])),
    )
    strategy._drive_exit = MethodType(Strategy._drive_exit, strategy)
    strategy._protection_missing = MethodType(Strategy._protection_missing, strategy)
    return strategy, calls


def _bar(low, close=None):
    value = lambda v: SimpleNamespace(as_double=lambda: v)  # noqa: E731
    return SimpleNamespace(bar_type="BAR", low=value(low), close=value(close or low))


def test_stop_latches_reduce_only_close_until_flat_without_pending():
    state = {"long": True}
    strategy, calls = _bar_strategy(state, _PriceChangeSnapshot(0.0, 90.0), long_stop=95.0,
                                    source_position=1)
    Strategy.on_bar(strategy, _bar(94.0))
    assert calls == ["cancel", ("close", True)] and strategy._exit_pending
    strategy._update_signal = lambda bar: _PriceChangeSnapshot(0.1, 90.0)  # buy signal while latched
    Strategy.on_bar(strategy, _bar(99.0))
    assert calls[-2:] == ["cancel", ("close", True)] and strategy._exit_pending
    state.update(long=False, pending=True)
    Strategy.on_bar(strategy, _bar(99.0))
    assert strategy._exit_pending
    state["pending"] = False
    Strategy.on_bar(strategy, _bar(99.0))
    assert not strategy._exit_pending
    strategy._submit_long_entry.assert_not_called()


def test_entry_only_when_flat_and_goes_through_sizing():
    state = {"long": False}
    strategy, calls = _bar_strategy(state, _PriceChangeSnapshot(0.06, 90.0))
    Strategy.on_bar(strategy, _bar(100.0, close=101.0))
    strategy._submit_long_entry.assert_called_once_with(101.0)
    assert strategy._long_stop == 90.0 and strategy._source_position == 1
    state["long"] = True  # a failed close left the position open: no add-on
    strategy, calls = _bar_strategy(state, _PriceChangeSnapshot(0.06, 90.0), source_position=-1)
    Strategy.on_bar(strategy, _bar(100.0))
    strategy._submit_long_entry.assert_not_called()


def test_restart_without_stop_or_record_latches_reduce_only_close():
    for long_stop, orphan in ((None, False), (95.0, True)):
        state = {"long": True, "orphan": orphan}
        # Restart: first bar has no price change yet (warm-up) and a buy-sized jump later.
        strategy, calls = _bar_strategy(state, _PriceChangeSnapshot(None, 90.0), long_stop=long_stop)
        Strategy.on_bar(strategy, _bar(100.0))
        assert calls == ["cancel", ("close", True)] and strategy._exit_pending
        strategy._update_signal = lambda bar: _PriceChangeSnapshot(0.2, 90.0)
        Strategy.on_bar(strategy, _bar(100.0))
        assert calls[-2:] == ["cancel", ("close", True)]
        state["long"] = False
        Strategy.on_bar(strategy, _bar(100.0))
        assert not strategy._exit_pending
        strategy._submit_long_entry.assert_not_called()


def test_rejected_sizing_submits_nothing():
    submitted = []
    strategy = SimpleNamespace(instrument=object(), _qty=Mock(return_value=None),
                               config=SimpleNamespace(instrument_id="TEST"),
                               order_factory=SimpleNamespace(market=lambda **kw: kw),
                               submit_order=submitted.append)
    assert Strategy._submit_long_entry(strategy, 100.0) is False
    assert submitted == []
