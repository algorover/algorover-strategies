"""Strategy Refactor V3 managed-sizing contract tests for this package."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.multiple_indicator_quantitative_trading import strategy as module
from strategies.multiple_indicator_quantitative_trading.strategy import MultipleIndicatorQuantitativeTradingStrategy, MultipleIndicatorQuantitativeTradingConfig

PACKAGE = Path(__file__).resolve().parents[1]
SLUG = json.loads((PACKAGE / "marketplace.json").read_text())["slug"]


def _full_preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _preset() -> dict:
    return _full_preset()["strategy"]


def _stub(**overrides):
    cfg = {**_preset(), **overrides}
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
    with patch.object(module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = MultipleIndicatorQuantitativeTradingStrategy._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache,
                                   [stub.config.instrument_id], fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


@pytest.mark.parametrize("leverage", [1.0, 2.0])
def test_approval_linear_in_leverage_with_contract_multiplier(leverage, capsys):
    stub = _stub(leverage=leverage, max_equivalent_leverage=max(leverage, _preset()["max_equivalent_leverage"]))
    c = stub.config
    quantity = _size(stub)
    expected = c.initial_capital * leverage * c.order_fraction / (100.0 * 2.0)
    assert float(quantity) == pytest.approx(expected, abs=0.01)
    event = _event(capsys)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG
    assert event["context"]["target_notional"] == pytest.approx(
        c.initial_capital * leverage * c.order_fraction)


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_rejects_excess_exposure(kind, capsys):
    stub = _stub()
    c = stub.config
    cap = c.initial_capital * c.max_equivalent_leverage
    kwargs = {"position": {"gross": cap}, "reservation": {"reserved": cap}}[kind]
    assert _size(stub, **kwargs) is None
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
    reads = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not reads & {"balance_total", "balance_free", "account_for_venue"}


def test_preset_loads_into_config_class():
    config = MultipleIndicatorQuantitativeTradingConfig.parse(json.dumps(_preset()))
    strategy = MultipleIndicatorQuantitativeTradingStrategy(config)
    assert str(strategy.config.instrument_id) == _preset()["instrument_id"]
    assert config.order_fraction <= config.max_total_exposure_fraction <= 1.0


def test_invalid_envelope_rejected():
    preset = dict(_preset())
    preset["max_total_exposure_fraction"] = preset["order_fraction"] / 2
    with pytest.raises(ValueError, match="exposure envelope"):
        MultipleIndicatorQuantitativeTradingStrategy(MultipleIndicatorQuantitativeTradingConfig.parse(json.dumps(preset)))


def test_manifest_declarations_match_preset():
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    full = _full_preset()
    preset = full["strategy"]
    definitions = {item["name"]: item for item in manifest["parameter_definitions"]}
    assert definitions.keys() == preset.keys()
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    assert definitions["max_total_exposure_fraction"]["role"] == "strategy_private"
    assert definitions["max_total_exposure_fraction"]["editable"] is False
    profile = manifest["execution_profile"]
    assert profile["default_leverage"] == profile["required_leverage"] == preset["leverage"]
    assert profile["maximum_supported_leverage"] >= preset["leverage"]
    for venue in full["backtest"]["venues"].values():
        assert venue["starting_balance"] == preset["initial_capital"]
        assert venue.get("default_leverage", 1.0) == preset["leverage"]
    assert preset["order_fraction"] <= preset["max_total_exposure_fraction"] <= 1.0
    assert preset["max_equivalent_leverage"] >= preset["leverage"]
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    for text in manifest["limitations"] + manifest["capabilities"]:
        assert len(text) <= 256


# --- behaviour: martingale multiplier bound, stop latch, reversal, restart ----------

from types import MethodType  # noqa: E402
from unittest.mock import Mock  # noqa: E402

from strategies.multiple_indicator_quantitative_trading.strategy import _max_multiplier  # noqa: E402

METHODS = ("_actual_side", "_restore_from_position", "_submit_market_entry", "_latch_exit",
           "_is_flat")


def _behaviour(*, side: int, avg: float | None = 100.0, pending: bool = False, **cfg):
    calls = []
    state = {"side": side, "pending": pending}
    stub = SimpleNamespace(
        config=MultipleIndicatorQuantitativeTradingConfig.parse(json.dumps({**_preset(), **cfg})), id="S",
        _exit_pending=False, _deferred_entry=None, _logical_side=0, _entry_price=None,
        _bars_since_entry=0, _next_quantity=1.0, _latched_side=0,
        _previous_buy_condition=False, _previous_sell_condition=False,
        portfolio=SimpleNamespace(is_net_long=lambda i: state["side"] > 0,
                                  is_net_short=lambda i: state["side"] < 0),
        cache=SimpleNamespace(positions_open=lambda **kw: (
            [SimpleNamespace(avg_px_open=avg)] if state["side"] and avg is not None else [])),
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append("cancel"),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _open=Mock(),
    )
    for name in METHODS:
        setattr(stub, name, MethodType(getattr(MultipleIndicatorQuantitativeTradingStrategy, name), stub))
    return stub, calls, state


def _signals(buy: bool, sell: bool):
    """Patch indicators so _process_bar reaches the order logic with given edges."""
    ready = SimpleNamespace(value=1.0, update=lambda *a: None, initialized=True, trend=1)
    return {
        "ema_fast": ready, "ema_slow": ready, "macd_long_ema": ready, "macd_signal_ema": ready,
        "volume_ema": ready, "rsi": ready, "adx": ready, "supertrend": ready, "vwap": ready,
        "vwma": ready,
    }, (buy, sell)


def _run(stub, bar, buy=False, sell=False):
    indicators, edges = _signals(buy, sell)
    for key, value in indicators.items():
        setattr(stub, key, value)
    with patch.object(module, "composite_conditions", return_value=edges), \
            patch.object(module, "edge_signals", return_value=(buy, sell, 0)):
        MultipleIndicatorQuantitativeTradingStrategy._process_bar(stub, bar, allow_orders=True)


def _bar(high: float, low: float, close: float = 100.0):
    return SimpleNamespace(high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close),
                           volume=SimpleNamespace(as_double=lambda: 1.0), ts_event=0)


def test_martingale_multiplier_scales_target_and_is_bounded(capsys):
    stub = _stub(averaging_position=False, max_total_exposure_fraction=0.1)
    c = stub.config
    snapshot = SimpleNamespace(current_equity=c.initial_capital, current_gross_exposure=0.0,
                               reserved_open_order_exposure=0.0)
    with patch.object(module, "account_exposure_snapshot", return_value=snapshot):
        quantity = MultipleIndicatorQuantitativeTradingStrategy._quantity(stub, 100.0, 1024.0)
    expected = c.initial_capital * c.leverage * c.order_fraction * 1024.0 / 200.0
    assert float(quantity) == pytest.approx(expected, abs=0.01)
    assert _max_multiplier(1024) == 1024.0 and _max_multiplier(1000) == 512.0


def test_martingale_invariant_rejected_when_envelope_too_small():
    preset = dict(_preset())
    preset["averaging_position"] = False
    with pytest.raises(ValueError, match="martingale"):
        MultipleIndicatorQuantitativeTradingStrategy(MultipleIndicatorQuantitativeTradingConfig.parse(json.dumps(preset)))
    preset["max_total_exposure_fraction"] = preset["order_fraction"] * 1024
    MultipleIndicatorQuantitativeTradingStrategy(MultipleIndicatorQuantitativeTradingConfig.parse(json.dumps(preset)))


def test_source_stop_latches_and_blocks_same_bar_entry():
    stub, calls, state = _behaviour(side=1)
    stub._logical_side, stub._entry_price = 1, 100.0
    _run(stub, _bar(100.1, 99.0), sell=True)
    assert calls == ["cancel", ("close", True)] and stub._exit_pending
    stub._open.assert_not_called()
    state["side"], state["pending"] = 0, True
    _run(stub, _bar(100.1, 99.9))
    assert stub._exit_pending and calls[-1] == "cancel"
    state["pending"] = False
    _run(stub, _bar(100.1, 99.9), buy=True)
    assert not stub._exit_pending
    stub._open.assert_not_called()


def test_reversal_closes_first_and_opens_after_position_closed():
    stub, calls, state = _behaviour(side=1)
    stub._logical_side, stub._entry_price = 1, 100.0
    _run(stub, _bar(100.2, 99.8), sell=True)
    assert calls == [("close", True)]
    stub._open.assert_not_called()
    assert stub._deferred_entry == (-1, 100.0, 1.0)
    state["side"] = 0
    MultipleIndicatorQuantitativeTradingStrategy.on_position_closed(stub, SimpleNamespace(instrument_id=stub.config.instrument_id))
    stub._open.assert_called_once_with(-1, 100.0, 1.0)


def test_deferred_reversal_not_opened_while_exposed_or_pending():
    stub, _, state = _behaviour(side=1)
    stub._logical_side, stub._entry_price = 1, 100.0
    _run(stub, _bar(100.2, 99.8), sell=True)
    MultipleIndicatorQuantitativeTradingStrategy.on_position_closed(stub, SimpleNamespace(instrument_id=stub.config.instrument_id))
    stub._open.assert_not_called()


def test_restart_readopts_position_at_avg_px_open():
    stub, calls, _ = _behaviour(side=-1, avg=120.0)
    _run(stub, _bar(120.1, 119.9, 120.0))
    assert stub._logical_side == -1 and stub._entry_price == 120.0
    assert calls == []
    _run(stub, _bar(120.7, 119.9, 120.5))  # 0.5% above the actual fill
    assert calls == ["cancel", ("close", True)] and stub._exit_pending


def test_restart_without_position_record_is_closed_by_latch():
    stub, calls, _ = _behaviour(side=1, avg=None)
    _run(stub, _bar(100.1, 99.9))
    assert calls == ["cancel", ("close", True)] and stub._exit_pending


def test_fixed_quantity_mapping_uses_median_close():
    preset = _preset()
    assert preset["order_fraction"] == pytest.approx(1.0 * 75.065 / (100000.0 * 10.0), rel=1e-9)
    assert preset["order_fraction"] * 1.2 <= preset["max_total_exposure_fraction"]


def test_invalid_stop_rejected():
    preset = dict(_preset())
    preset["stop_loss_percent"] = 0.001
    with pytest.raises(ValueError, match="stop_loss_percent"):
        MultipleIndicatorQuantitativeTradingStrategy(MultipleIndicatorQuantitativeTradingConfig.parse(json.dumps(preset)))
