from __future__ import annotations

import unittest
from collections import deque

from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from strategies.kifiers_hidden_mfi_stoch import KifiersHiddenMfiStochConfig
from strategies.kifiers_hidden_mfi_stoch import KifiersHiddenMfiStochStrategy
from strategies.kifiers_hidden_mfi_stoch.strategy import MoneyFlowIndex
from strategies.kifiers_hidden_mfi_stoch.strategy import RollingEma
from strategies.kifiers_hidden_mfi_stoch.strategy import WilderAtr
from strategies.kifiers_hidden_mfi_stoch.strategy import confirmed_pivot
from strategies.kifiers_hidden_mfi_stoch.strategy import exit_reason


class IndicatorTest(unittest.TestCase):
    def test_ema_uses_complete_simple_average_seed(self) -> None:
        indicator = RollingEma(3)
        indicator.update(1.0)
        indicator.update(2.0)
        self.assertIsNone(indicator.value)
        indicator.update(3.0)
        self.assertEqual(indicator.value, 2.0)
        indicator.update(4.0)
        self.assertEqual(indicator.value, 3.0)

    def test_atr_uses_wilder_smoothing(self) -> None:
        indicator = WilderAtr(3)
        indicator.update(11.0, 9.0, 10.0)
        indicator.update(13.0, 10.0, 12.0)
        indicator.update(14.0, 11.0, 13.0)
        self.assertAlmostEqual(indicator.value or 0.0, 8.0 / 3.0)
        indicator.update(15.0, 13.0, 14.0)
        self.assertAlmostEqual(indicator.value or 0.0, (8.0 / 3.0 * 2.0 + 2.0) / 3.0)

    def test_mfi_uses_close_and_volume_money_flows(self) -> None:
        indicator = MoneyFlowIndex(3)
        indicator.update(10.0, 2.0)
        indicator.update(12.0, 2.0)
        indicator.update(9.0, 2.0)
        self.assertAlmostEqual(indicator.value or 0.0, 100.0 - 100.0 / (1.0 + 24.0 / 18.0))

    def test_confirmed_pivot_returns_center_after_right_bars(self) -> None:
        values = deque([3.0, 2.0, 1.0, 2.0, 3.0], maxlen=5)
        self.assertEqual(confirmed_pivot(values, 2, 2, high=False), 1.0)
        self.assertIsNone(confirmed_pivot(values, 2, 2, high=True))


class ExitRuleTest(unittest.TestCase):
    def test_take_profit_uses_intrabar_high(self) -> None:
        reason = exit_reason(
            high=110.0,
            close=105.0,
            entry_price=100.0,
            support_price=90.0,
            take_profit_pct=10.0,
        )
        self.assertEqual(reason, "take_profit")

    def test_stop_uses_confirmed_close_against_captured_support(self) -> None:
        reason = exit_reason(
            high=95.0,
            close=89.0,
            entry_price=100.0,
            support_price=90.0,
            take_profit_pct=10.0,
        )
        self.assertEqual(reason, "stop_loss")


class PackageContractTest(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        import strategies.kifiers_hidden_mfi_stoch as package

        self.assertEqual(
            package.__all__,
            ["KifiersHiddenMfiStochConfig", "KifiersHiddenMfiStochStrategy"],
        )

    def test_local_discovery_resolves_strategy(self) -> None:
        descriptor = resolve_strategy(
            "kifiers_hidden_mfi_stoch",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.config_cls, KifiersHiddenMfiStochConfig)
        self.assertIs(descriptor.strategy_cls, KifiersHiddenMfiStochStrategy)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.kifiers_hidden_mfi_stoch import strategy as _module
from strategies.kifiers_hidden_mfi_stoch.strategy import KifiersHiddenMfiStochStrategy as _Strategy
from strategies.kifiers_hidden_mfi_stoch.strategy import KifiersHiddenMfiStochConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]


def _v3_preset(name: str = "default") -> dict:
    return _json.loads((_PACKAGE / f"configs/{name}.json").read_text())


def _v3_config(**overrides):
    from nautilus_trader.model.data import BarType
    from nautilus_trader.model.identifiers import InstrumentId

    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "kifiers-hidden-mfi-stoch"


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
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.99, 'max_total_exposure_fraction': 0.98},
    {'max_total_exposure_fraction': 1.5},
    {'stop_loss_pct': 0.05},
    {'stop_loss_pct': 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _Strategy(_v3_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Source sizing mapping.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- exits, restart and latch ------------------------------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side


def _stub(*, long=False, avg=100.0, record=True, pending=False, enter=False, support=None):
    calls = []
    state = {"long": long, "pending": pending}
    state["positions"] = [_NS(avg_px_open=avg, quantity=_NS(as_double=lambda: 1.0))] if long and record else []
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": "X.BINANCE"})
    stub = _NS(
        id="S-1", config=cfg, _support_price=support, _exit_pending=False,
        _engine=_NS(update=lambda **kw: _NS(enter_long=enter, support_price=support)),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_flat=lambda i: not state["long"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
    )
    stub._submit_long = lambda close: calls.append(("enter", _Side.BUY))
    for name in ("_process_bar", "_latch_exit", "_has_pending", "_average_entry_price"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _vbar(high=101.0, low=99.0, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(high=f(high), low=f(low), close=f(close), volume=f(1.0))


def test_flat_signal_enters():
    stub, calls, _ = _stub(enter=True)
    stub._process_bar(_vbar(), allow_orders=True)
    assert calls == [("enter", _Side.BUY)]


def test_stop_loss_from_actual_fill_latches_reduce_only_close():
    stub, calls, state = _stub(long=True)
    stub._process_bar(_vbar(low=92.01), allow_orders=True)
    assert calls == []
    stub._process_bar(_vbar(low=92.0), allow_orders=True)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, positions=[], pending=True)
    stub._engine = _NS(update=lambda **kw: _NS(enter_long=True, support_price=None))
    stub._process_bar(_vbar(), allow_orders=True)
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    stub._process_bar(_vbar(), allow_orders=True)
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_source_take_profit_latches_close():
    stub, calls, _ = _stub(long=True)
    stub._process_bar(_vbar(high=110.0), allow_orders=True)
    assert calls == [("cancel",), ("close", True)]


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _stub(long=True, avg=200.0)
    stub._process_bar(_vbar(high=201.0, low=184.01, close=190.0), allow_orders=True)
    assert calls == []
    stub._process_bar(_vbar(high=201.0, low=184.0, close=190.0), allow_orders=True)
    assert calls == [("cancel",), ("close", True)]


def test_restart_without_position_record_is_closed():
    stub, calls, _ = _stub(long=True, record=False)
    stub._process_bar(_vbar(), allow_orders=True)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_open_position_never_adds():
    stub, calls, _ = _stub(long=True, enter=True)
    stub._process_bar(_vbar(), allow_orders=True)
    assert calls == []


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(enter=True, pending=True)
    stub._process_bar(_vbar(), allow_orders=True)
    assert calls == []
