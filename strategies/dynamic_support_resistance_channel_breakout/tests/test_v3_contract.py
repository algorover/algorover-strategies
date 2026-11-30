"""Strategy Refactor V3 managed-sizing contract tests."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.dynamic_support_resistance_channel_breakout import strategy as module
from strategies.dynamic_support_resistance_channel_breakout.strategy import DynamicSupportResistanceChannelBreakout, DynamicSupportResistanceChannelBreakoutConfig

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
        result = DynamicSupportResistanceChannelBreakout._qty(strategy, 100.0)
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
    assert event["strategy_slug"] == "dynamic-support-resistance-channel-breakout" == _manifest()["slug"]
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
        DynamicSupportResistanceChannelBreakout(DynamicSupportResistanceChannelBreakoutConfig.parse(json.dumps({**preset, "order_fraction": 0.9,
                                              "max_total_exposure_fraction": 0.5})))
    with pytest.raises(ValueError):
        DynamicSupportResistanceChannelBreakout(DynamicSupportResistanceChannelBreakoutConfig.parse(json.dumps({**preset, "max_total_exposure_fraction": 1.5})))


def test_preset_loads_and_manifest_declares_v3_contract():
    preset = _preset()
    config = DynamicSupportResistanceChannelBreakoutConfig.parse(json.dumps(preset))
    DynamicSupportResistanceChannelBreakout(config)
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


from types import MethodType  # noqa: E402
from unittest.mock import Mock  # noqa: E402

from strategies.dynamic_support_resistance_channel_breakout.strategy import (  # noqa: E402
    BreakoutDecision,
    _stop_hit,
)

Strategy = DynamicSupportResistanceChannelBreakout


def test_stop_hit_uses_actual_average_fill_and_fails_closed():
    assert not _stop_hit(is_long=True, avg_entry_price=100.0, low=90.01, high=101.0, stop_loss_pct=10.0)
    assert _stop_hit(is_long=True, avg_entry_price=100.0, low=90.0, high=101.0, stop_loss_pct=10.0)
    assert not _stop_hit(is_long=False, avg_entry_price=100.0, low=99.0, high=109.99, stop_loss_pct=10.0)
    assert _stop_hit(is_long=False, avg_entry_price=100.0, low=99.0, high=110.0, stop_loss_pct=10.0)
    assert _stop_hit(is_long=True, avg_entry_price=None, low=150.0, high=150.0, stop_loss_pct=10.0)


def _bar_strategy(state, side, *, avg=100.0):
    calls = []
    strategy = SimpleNamespace(
        config=SimpleNamespace(instrument_id="TEST", bar_type="BAR", stop_loss_pct=10.0),
        instrument=object(), id="S", _exit_pending=False, _pending_entry=None,
        source=SimpleNamespace(update=lambda **kw: BreakoutDecision(side)),
        portfolio=SimpleNamespace(
            is_net_long=lambda ident: state["side"] == "long",
            is_net_short=lambda ident: state["side"] == "short",
            is_flat=lambda ident: state["side"] is None),
        cache=SimpleNamespace(positions_open=lambda **kw: (
            [SimpleNamespace(avg_px_open=avg)] if state["side"] else [])),
        _has_pending=lambda: state.get("pending", False),
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        _submit_entry=Mock(),
    )
    strategy._stop_required = MethodType(Strategy._stop_required, strategy)
    strategy._try_pending_entry = MethodType(Strategy._try_pending_entry, strategy)
    return strategy, calls


def _bar(low, high=None, close=None):
    close = low if close is None else close
    high = low if high is None else high
    value = lambda v: SimpleNamespace(as_double=lambda: v)  # noqa: E731
    return SimpleNamespace(bar_type="BAR", low=value(low), high=value(high), close=value(close),
                           volume=value(1.0))


def test_stop_latches_reduce_only_close_until_flat_without_pending():
    state = {"side": "long"}
    strategy, calls = _bar_strategy(state, 1)
    Strategy._process_bar(strategy, _bar(89.0), allow_orders=True)
    assert calls == ["cancel", ("close", True)] and strategy._exit_pending
    Strategy._process_bar(strategy, _bar(99.0), allow_orders=True)
    assert calls[-2:] == ["cancel", ("close", True)] and strategy._exit_pending
    state.update(side=None, pending=True)
    Strategy._process_bar(strategy, _bar(99.0), allow_orders=True)
    assert strategy._exit_pending
    state["pending"] = False
    Strategy._process_bar(strategy, _bar(99.0), allow_orders=True)
    assert not strategy._exit_pending
    strategy._submit_entry.assert_not_called()


def test_short_stop_uses_bar_high():
    state = {"side": "short"}
    strategy, calls = _bar_strategy(state, 0)
    Strategy._process_bar(strategy, _bar(100.0, high=110.0), allow_orders=True)
    assert calls == ["cancel", ("close", True)] and strategy._exit_pending


def test_reversal_closes_first_and_opens_only_when_flat():
    state = {"side": "short"}
    strategy, calls = _bar_strategy(state, 1)
    Strategy._process_bar(strategy, _bar(100.0), allow_orders=True)
    assert calls == [("close", True)]
    strategy._submit_entry.assert_not_called()
    Strategy.on_position_closed(strategy, None)
    strategy._submit_entry.assert_not_called()  # still reported short
    state["side"] = None
    Strategy.on_position_closed(strategy, None)
    strategy._submit_entry.assert_called_once_with(1, 100.0)


def test_flat_signal_enters_once_and_warmup_never_trades():
    state = {"side": None}
    strategy, _ = _bar_strategy(state, -1)
    Strategy._process_bar(strategy, _bar(100.0), allow_orders=False)
    strategy._submit_entry.assert_not_called()
    Strategy._process_bar(strategy, _bar(100.0), allow_orders=True)
    strategy._submit_entry.assert_called_once_with(-1, 100.0)
    state["side"] = "short"
    strategy, calls = _bar_strategy(state, -1)
    Strategy._process_bar(strategy, _bar(100.0), allow_orders=True)
    strategy._submit_entry.assert_not_called()
    assert calls == []


def test_invalid_stop_loss_rejected():
    with pytest.raises(ValueError, match="stop_loss_pct"):
        Strategy(DynamicSupportResistanceChannelBreakoutConfig.parse(
            json.dumps({**_preset(), "stop_loss_pct": 0.05})))
