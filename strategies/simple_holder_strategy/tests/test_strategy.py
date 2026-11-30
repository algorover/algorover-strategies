from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.simple_holder_strategy.strategy import HolderState
from strategies.simple_holder_strategy.strategy import SimpleHolder
from strategies.simple_holder_strategy.strategy import SimpleHolderConfig
from strategies.simple_holder_strategy.strategy import next_holder_action


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


class SimpleHolderTests(unittest.TestCase):
    def test_source_defaults_construct_strategy(self) -> None:
        config = SimpleHolderConfig(
            instrument_id=INSTRUMENT,
            bar_type=BAR_TYPE,
            close_count=7,
        )
        strategy = SimpleHolder(config)

        self.assertEqual(strategy.config.close_count, 7)
        self.assertEqual(float(strategy.config.order_fraction), 0.00273973)

    def test_first_cycle_preserves_source_branch_order(self) -> None:
        state = HolderState()
        actions = []
        states = []

        for _ in range(10):
            action, state = next_holder_action(state, 7)
            actions.append(action)
            states.append(state)

        self.assertEqual(
            actions,
            ["buy", "close", "buy", "buy", "buy", "buy", "buy", "buy", "buy", "close"],
        )
        self.assertTrue(states[1].done)
        self.assertEqual(states[8].deal_count, 7)
        self.assertTrue(states[9].start_first_deal)
        self.assertEqual(states[9].deal_count, 0)

    def test_later_cycles_keep_done_and_repeat_buys(self) -> None:
        state = HolderState(start_first_deal=True, done=True, deal_count=0)
        actions = []

        for _ in range(9):
            action, state = next_holder_action(state, 7)
            actions.append(action)

        self.assertEqual(actions, ["buy"] * 8 + ["close"])
        self.assertTrue(state.done)
        self.assertTrue(state.start_first_deal)

    def test_invalid_close_count_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            next_holder_action(HolderState(), 0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = SimpleHolderConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            close_count=strategy_values["close_count"],
            order_fraction=strategy_values["order_fraction"],
        )

        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreater(config.close_count, 0)
        self.assertGreater(float(config.order_fraction), 0.0)
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], str(config.bar_type))



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from strategies.simple_holder_strategy import strategy as strategy_module  # noqa: E402

PACKAGE = _Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
Cls = strategy_module.SimpleHolder
CfgCls = strategy_module.SimpleHolderConfig


def _preset() -> dict:
    return _json.loads((PACKAGE / "configs/default.json").read_text())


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
        result = Cls._order_quantity(stub, 100.0, *args)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    base = _preset()["strategy"]
    one = _size(_sizing_stub(initial_capital=100000.0, leverage=1.0, max_equivalent_leverage=4.0))
    event = _event(capsys)
    two = _size(_sizing_stub(initial_capital=100000.0, leverage=2.0, max_equivalent_leverage=4.0))
    _event(capsys)
    expected = 100000.0 * base["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2.0 * expected, abs=0.01)
    assert float(two) > float(one)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "simple-holder-strategy"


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
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return CfgCls(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Cls(_config())
    manifest = _json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert 0 < strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.01},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Cls(_config(**overrides))


def test_stop_loss_hit_uses_scaled_boundaries():
    hit = strategy_module.stop_loss_hit
    assert hit(100.0, 90.0, 10.0)
    assert not hit(100.0, 90.01, 10.0)
    assert hit(None, 99.0, 10.0)


def _latch_stub(*, pending=False, positions=None):
    calls = []
    st = {"pending": pending, "positions": positions if positions is not None else []}
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=10.0),
        cache=SimpleNamespace(positions_open=lambda **kw: st["positions"]),
        _exit_pending=False,
        _has_pending_orders=lambda: st["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_latch_exit", "_stop_required"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    return stub, calls, st


def _hl_bar(high, low):
    return SimpleNamespace(high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low))


def test_stop_latch_closes_reduce_only_and_holds_until_flat():
    stub, calls, st = _latch_stub(positions=[SimpleNamespace(avg_px_open=100.0)])
    edge = 100.0 * (100.0 - 10.0) / 100.0
    assert not stub._stop_required(_hl_bar(101.0, edge + 0.01))
    assert stub._stop_required(_hl_bar(101.0, edge))
    assert stub._latch_exit(True) is True
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    st.update(positions=[], pending=True)
    assert stub._latch_exit(False) is True and stub._exit_pending is True
    st["pending"] = False
    assert stub._latch_exit(False) is False and stub._exit_pending is False


def test_restart_position_without_average_entry_is_closed():
    stub, _, _ = _latch_stub(positions=[])
    assert stub._stop_required(_hl_bar(101.0, 99.9))


def test_preset_maps_fixed_order_notional():
    cfg = _preset()["strategy"]
    assert cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"] == pytest.approx(10.0, rel=1e-5)
    buys = strategy_module.max_cycle_buys(cfg["close_count"])
    assert cfg["order_fraction"] * buys <= cfg["max_total_exposure_fraction"] <= 1.0


def test_cycle_allows_close_count_plus_one_buys_then_closes():
    state = strategy_module.HolderState(start_first_deal=True, done=True, deal_count=0)
    actions = []
    for _ in range(strategy_module.max_cycle_buys(7) + 1):
        action, state = strategy_module.next_holder_action(state, 7)
        actions.append(action)
    assert actions[:-1] == ["buy"] * 8 and actions[-1] == "close"


def test_last_cycle_buy_approved_and_next_rejected(capsys):
    stub = _sizing_stub()
    cfg = stub.config
    leg = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    assert _size(stub, gross=leg * (strategy_module.max_cycle_buys(cfg.close_count) - 1)) is not None
    _event(capsys)
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    assert _size(stub, gross=cap - leg / 2) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def test_latched_bar_does_not_advance_state_or_buy():
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR_TYPE, close_count=7),
        instrument=object(), _state=strategy_module.HolderState(),
        portfolio=SimpleNamespace(is_net_long=lambda i: True),
        _exit_pending=True, _stop_required=lambda bar: False, _latch_exit=lambda in_position: True,
        _order_quantity=lambda price: pytest.fail("buy on the latched path"),
    )
    Cls.on_bar(stub, SimpleNamespace(bar_type=BAR_TYPE))
    assert stub._state == strategy_module.HolderState()
