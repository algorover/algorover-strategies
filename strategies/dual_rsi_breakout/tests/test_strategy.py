import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.objects import Quantity
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_rsi_breakout import DualRsiBreakout, DualRsiBreakoutConfig
from strategies.dual_rsi_breakout import strategy as strategy_module
from strategies.dual_rsi_breakout.strategy import evaluate_signals, stop_hit

PACKAGE = Path(__file__).resolve().parents[1]


class DualRsiBreakoutTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DualRsiBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"
            ),
            fast_rsi_length=16,
            slow_rsi_length=31,
            oversold=91.0,
            fast_exit_level=70.0,
            slow_exit_level=68.0,
            sma_length=200,
            stop_loss_pct=10.0,
        )
        strategy = DualRsiBreakout(config)
        self.assertEqual(strategy.config.fast_rsi_length, 16)
        self.assertEqual(strategy.config.slow_rsi_length, 31)

    def test_signal_direction_and_strict_thresholds(self):
        flags = evaluate_signals(
            fast_rsi=30.0,
            slow_rsi=40.0,
            close=101.0,
            sma=100.0,
            oversold=91.0,
            fast_exit_level=70.0,
            slow_exit_level=68.0,
        )
        self.assertEqual(flags, (True, True, False, False))
        boundary_flags = evaluate_signals(
            fast_rsi=91.0,
            slow_rsi=68.0,
            close=100.0,
            sma=100.0,
            oversold=91.0,
            fast_exit_level=70.0,
            slow_exit_level=68.0,
        )
        self.assertEqual(boundary_flags, (False, False, True, False))

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = DualRsiBreakoutConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            **{
                key: value
                for key, value in strategy_values.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], str(config.bar_type))

    def test_local_discovery(self):
        descriptor = resolve_strategy(
            "dual_rsi_breakout", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DualRsiBreakout)
        self.assertIs(descriptor.config_cls, DualRsiBreakoutConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _instrument():
    return SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                           make_qty=lambda raw, round_down=False: int(raw * 100) / 100)


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
                           instrument=_instrument())


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, reserved_floor=None):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        if reserved_floor is None:
            result = DualRsiBreakout._entry_quantity(stub, 100.0)
        else:
            result = DualRsiBreakout._entry_quantity(stub, 100.0, reserved_floor=reserved_floor)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _events(capsys) -> list[dict]:
    return [json.loads(line.removeprefix("EDGE_EVENT "))
            for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]


def _assert_rejected(event):
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    events = _events(capsys)
    assert one == pytest.approx(100000.0 * 1.0 * 0.25 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2 * one, abs=0.01)
    assert events[0]["event"] == "order_sizing.approved"
    assert events[0]["strategy_slug"] == "dual-rsi-breakout"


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
    events = _events(capsys)
    assert len(events) == 1
    _assert_rejected(events[0])


def test_last_allowed_leg_succeeds_and_next_leg_rejected(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    leg = stub.config.initial_capital * stub.config.order_fraction
    assert _size(stub, gross=leg) is not None
    assert _size(stub, gross=2 * leg) is None
    events = _events(capsys)
    assert events[0]["event"] == "order_sizing.approved"
    _assert_rejected(events[1])


def test_same_event_leg_is_reserved_without_double_counting(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    leg = stub.config.initial_capital * stub.config.order_fraction
    assert _size(stub, reserved_floor=leg) is not None
    assert _size(stub, reserved=leg, reserved_floor=leg) is not None
    assert _size(stub, reserved_floor=2 * leg) is None
    events = _events(capsys)
    assert events[0]["context"]["reserved_open_order_exposure"] == leg
    assert events[1]["context"]["reserved_open_order_exposure"] == leg
    _assert_rejected(events[2])


def test_static_leg_invariant_bounds_envelope():
    cfg = _preset()["strategy"]
    assert cfg["order_fraction"] * strategy_module.MAX_ENTRIES <= cfg["max_total_exposure_fraction"] <= 1.0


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


def test_stop_boundary_uses_scaled_comparison():
    assert stop_hit(100.0, 90.0, 10.0)
    assert not stop_hit(100.0, 90.01, 10.0)


BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL")
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"


def _bar_stub(*, positions=(), pending=False, values=(30.0, 30.0, 90.0), snapshot_reserved=0.0):
    calls = []
    state = {"positions": list(positions), "pending": pending}
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT, "bar_type": BAR}
    stub = SimpleNamespace(
        id="S-1", instrument=_instrument(), config=SimpleNamespace(**cfg),
        portfolio=object(),
        cache=SimpleNamespace(
            positions_open=lambda **kw: state["positions"],
            orders_open=lambda **kw: [object()] if state["pending"] else [],
            orders_inflight=lambda **kw: [],
        ),
        _advance=lambda bar: values,
        _exit_pending=False, _last_sizing_reserved=0.0, _fast_entries=[], _slow_entries=[],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        submit_order=lambda order: calls.append(("submit",) + order),
        order_factory=SimpleNamespace(
            market=lambda **kw: (kw["order_side"], kw["quantity"], kw.get("reduce_only", False)),
        ),
    )
    for name in ("_stop_triggered", "_latch_exit", "_is_flat", "_has_pending", "_entry_count",
                 "_add_entry", "_entry_quantity", "_close_leg"):
        setattr(stub, name, MethodType(getattr(DualRsiBreakout, name), stub))
    snapshot = SimpleNamespace(current_equity=100000.0, current_gross_exposure=0.0,
                               reserved_open_order_exposure=snapshot_reserved)
    return stub, calls, state, snapshot


def _market_bar(low, close):
    return SimpleNamespace(bar_type=BAR, low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_same_bar_second_leg_reserves_first_leg_notional(capsys):
    stub, calls, _, snapshot = _bar_stub()
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot):
        DualRsiBreakout.on_bar(stub, _market_bar(99.0, 100.0))
    events = _events(capsys)
    assert [e["event"] for e in events] == ["order_sizing.approved", "order_sizing.approved"]
    first_notional = events[0]["context"]["actual_notional"]
    assert events[1]["context"]["reserved_open_order_exposure"] == pytest.approx(first_notional)
    assert [c[:2] for c in calls] == [("submit", OrderSide.BUY), ("submit", OrderSide.BUY)]
    assert len(stub._fast_entries) == len(stub._slow_entries) == 1


def test_no_third_leg_after_two_entries(capsys):
    stub, calls, _, snapshot = _bar_stub()
    stub._fast_entries.append(1.0)
    stub._slow_entries.append(1.0)
    stub.cache.positions_open = lambda **kw: [SimpleNamespace(avg_px_open=100.0, quantity=2.0)]
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot):
        DualRsiBreakout.on_bar(stub, _market_bar(99.0, 100.0))
    assert calls == [] and _events(capsys) == []


def test_stop_cancels_closes_reduce_only_latches_and_skips_entries(capsys):
    position = SimpleNamespace(avg_px_open=100.0, quantity=2.0)
    stub, calls, _, snapshot = _bar_stub(positions=[position])
    stub._fast_entries.append(2.0)
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot):
        DualRsiBreakout.on_bar(stub, _market_bar(90.0, 91.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._fast_entries == []
    assert _events(capsys) == []


def test_net_position_without_strategy_record_is_closed():
    stub, calls, state, _ = _bar_stub(positions=[SimpleNamespace(avg_px_open=100.0, quantity=1.0)])
    stub.cache.positions_open = (
        lambda **kw: [] if "strategy_id" in kw else state["positions"]
    )
    DualRsiBreakout.on_bar(stub, _market_bar(99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending(capsys):
    stub, calls, state, snapshot = _bar_stub(pending=True)
    stub._exit_pending = True
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot):
        DualRsiBreakout.on_bar(stub, _market_bar(99.0, 100.0))
        assert stub._exit_pending is True and not [c for c in calls if c[0] == "submit"]
        state["pending"] = False
        DualRsiBreakout.on_bar(stub, _market_bar(99.0, 100.0))
    assert stub._exit_pending is False
    assert [c[:2] for c in calls if c[0] == "submit"] == [("submit", OrderSide.BUY)] * 2


def test_leg_exit_is_reduce_only():
    stub, calls, _, _ = _bar_stub(values=(80.0, 30.0, 90.0))
    stub._fast_entries.append(Quantity.from_str("1.00"))
    stub.instrument = SimpleNamespace(make_qty=lambda raw: Quantity.from_str(f"{raw}"), multiplier=2.0)
    stub.cache.positions_open = lambda **kw: [SimpleNamespace(avg_px_open=100.0, quantity=1.0)]
    stub._entry_quantity = lambda price, reserved_floor=None: None
    DualRsiBreakout.on_bar(stub, _market_bar(99.0, 100.0))
    assert calls[-1][1] == OrderSide.SELL and calls[-1][3] is True
    assert stub._fast_entries == []


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DualRsiBreakoutConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"oversold": 101.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DualRsiBreakout(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DualRsiBreakout(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.25)
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds

if __name__ == "__main__":
    unittest.main()
