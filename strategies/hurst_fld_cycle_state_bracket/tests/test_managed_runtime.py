"""Strategy Refactor V3 managed sizing, exposure, exit and declaration tests."""
from __future__ import annotations

import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.hurst_fld_cycle_state_bracket import HurstFldCycleStateBracket, HurstFldCycleStateBracketConfig
from strategies.hurst_fld_cycle_state_bracket import strategy as module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = InstrumentId.from_str("SOLUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("SOLUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())["strategy"]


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
        result = HurstFldCycleStateBracket._qty(strategy, 100.0)
    reader.assert_called_once_with(strategy.portfolio, strategy.cache,
                                   [strategy.config.instrument_id], fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_approval_linear_in_leverage_with_contract_multiplier(scale, capsys):
    base = _preset()
    strategy = _sizing_strategy(leverage=base["leverage"] * scale,
                                max_equivalent_leverage=base["max_equivalent_leverage"] * scale)
    c = strategy.config
    expected = c.initial_capital * c.leverage * c.order_fraction / (100.0 * 2.0)
    assert float(_size(strategy)) == pytest.approx(expected, abs=0.01)
    event = _event(capsys)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "hurst-fld-cycle-state-bracket"
    assert event["context"]["target_notional"] == pytest.approx(
        c.initial_capital * c.leverage * c.order_fraction)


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


def test_preset_loads_and_maps_legacy_sizing():
    config = HurstFldCycleStateBracketConfig.parse(json.dumps(_preset()))
    strategy = HurstFldCycleStateBracket(config)
    assert strategy.config.instrument_id == INSTRUMENT
    assert config.leverage * config.order_fraction == pytest.approx(0.3)


def test_manifest_declarations_match_preset():
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    preset = _preset()
    definitions = {item["name"]: item for item in manifest["parameter_definitions"]}
    assert definitions.keys() == preset.keys()
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    assert definitions["max_total_exposure_fraction"]["role"] == "strategy_private"
    assert definitions["max_total_exposure_fraction"]["editable"] is False
    profile = manifest["execution_profile"]
    assert profile["default_leverage"] == profile["required_leverage"] == preset["leverage"]
    assert profile["maximum_supported_leverage"] >= preset["leverage"]
    backtest = json.loads((PACKAGE / "configs/default.json").read_text())["backtest"]
    for venue in backtest["venues"].values():
        assert venue["starting_balance"] == preset["initial_capital"]
        assert venue.get("default_leverage", 1.0) == preset["leverage"]
    for variant in backtest.get("venue_variants", {}).values():
        for venue in variant["venues"].values():
            assert venue.get("default_leverage", 1.0) == preset["leverage"]
    assert preset["order_fraction"] <= preset["max_total_exposure_fraction"] <= 1.0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


def _bar(*, high=100.0, low=100.0, close=100.0):
    value = lambda v: SimpleNamespace(as_double=lambda: v)  # noqa: E731
    return SimpleNamespace(bar_type="SIG", high=value(high), low=value(low), close=value(close))


def _snap(price, signal, trade, state):
    return SimpleNamespace(price=price, signal=signal, trade=trade, trend=0.0, state=state)


def _live(*, prev=None, current=None, net="flat", avg=100.0, positions=True, pending=False):
    calls = []
    state = {"net": net}
    strategy = SimpleNamespace(
        config=SimpleNamespace(instrument_id="TEST", stop_loss_pct=5.0),
        id="S", instrument=object(), signal_bar_type="SIG",
        _exit_pending=False, _deferred_entry=None,
        _engine=SimpleNamespace(prev_snapshot=prev),
        _advance=lambda bar: current,
        portfolio=SimpleNamespace(is_net_long=lambda i: state["net"] == "long",
                                  is_net_short=lambda i: state["net"] == "short"),
        cache=SimpleNamespace(positions_open=lambda **kw: (
            [SimpleNamespace(avg_px_open=avg)] if positions and state["net"] != "flat" else [])),
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append("cancel"),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=Mock(),
    )
    for name in ("_stop_hit", "_latch_exit", "_enter_or_defer", "_is_flat"):
        setattr(strategy, name, MethodType(getattr(HurstFldCycleStateBracket, name), strategy))
    return strategy, calls, state


BUY = dict(prev=_snap(99.0, 100.0, 90.0, 1), current=_snap(101.0, 100.0, 90.0, 1))
SELL = dict(prev=_snap(101.0, 100.0, 110.0, 6), current=_snap(99.0, 100.0, 110.0, 6))


def test_flat_signal_opens_through_sizing_path():
    strategy, calls, _ = _live(**BUY)
    HurstFldCycleStateBracket.on_bar(strategy, _bar())
    strategy._enter.assert_called_once_with(OrderSide.BUY, 100.0)
    assert calls == []


def test_reversal_closes_first_and_does_not_open_while_opposite_open():
    strategy, calls, state = _live(net="long", **SELL)
    HurstFldCycleStateBracket.on_bar(strategy, _bar())
    assert calls == [("close", True)]
    strategy._enter.assert_not_called()
    assert strategy._deferred_entry == (OrderSide.SELL, 100.0)
    event = SimpleNamespace(instrument_id="TEST")
    HurstFldCycleStateBracket.on_position_closed(strategy, event)  # still long: no open
    strategy._enter.assert_not_called()
    strategy._deferred_entry = (OrderSide.SELL, 100.0)
    state["net"] = "flat"
    HurstFldCycleStateBracket.on_position_closed(strategy, event)
    strategy._enter.assert_called_once_with(OrderSide.SELL, 100.0)


def test_stop_latches_reduce_only_close_until_flat_without_pending():
    strategy, calls, state = _live(net="long", **BUY)
    HurstFldCycleStateBracket.on_bar(strategy, _bar(low=95.0))
    assert calls == ["cancel", ("close", True)] and strategy._exit_pending
    HurstFldCycleStateBracket.on_bar(strategy, _bar())
    assert calls[-2:] == ["cancel", ("close", True)] and strategy._exit_pending
    state["net"] = "flat"
    strategy._has_pending = lambda: True
    HurstFldCycleStateBracket.on_bar(strategy, _bar())
    assert strategy._exit_pending
    strategy._has_pending = lambda: False
    HurstFldCycleStateBracket.on_bar(strategy, _bar())
    assert not strategy._exit_pending
    strategy._enter.assert_not_called()


def test_stop_boundary_is_scaled_from_actual_fill():
    strategy, _, _ = _live(net="long")
    assert strategy._stop_hit(100.0, 95.0, is_long=True)
    assert not strategy._stop_hit(100.0, 95.01, is_long=True)
    strategy, _, _ = _live(net="short")
    assert strategy._stop_hit(105.0, 100.0, is_long=False)
    assert not strategy._stop_hit(104.99, 100.0, is_long=False)


def test_restart_position_without_state_rebuilds_stop_from_avg_px_open():
    strategy, calls, _ = _live(net="short", avg=100.0)
    HurstFldCycleStateBracket.on_bar(strategy, _bar(high=104.0))
    assert calls == [] and not strategy._exit_pending
    HurstFldCycleStateBracket.on_bar(strategy, _bar(high=105.5))
    assert calls == ["cancel", ("close", True)] and strategy._exit_pending


def test_net_position_without_position_record_is_closed():
    strategy, calls, _ = _live(net="long", positions=False)
    HurstFldCycleStateBracket.on_bar(strategy, _bar())
    assert calls == ["cancel", ("close", True)] and strategy._exit_pending


def test_invalid_config_rejected():
    with pytest.raises(ValueError, match="exposure envelope"):
        HurstFldCycleStateBracket(HurstFldCycleStateBracketConfig(
            instrument_id=INSTRUMENT, bar_type=BAR_TYPE,
            order_fraction=0.5, max_total_exposure_fraction=0.4))
    with pytest.raises(ValueError, match="<= 1"):
        HurstFldCycleStateBracket(HurstFldCycleStateBracketConfig(
            instrument_id=INSTRUMENT, bar_type=BAR_TYPE, max_total_exposure_fraction=1.5))
    with pytest.raises(ValueError, match="stop_loss_pct"):
        HurstFldCycleStateBracket(HurstFldCycleStateBracketConfig(
            instrument_id=INSTRUMENT, bar_type=BAR_TYPE, stop_loss_pct=0.01))
