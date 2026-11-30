import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.stepped_trailing_stop_partial_profit import (
    SteppedTrailingStopPartialProfit,
    SteppedTrailingStopPartialProfitConfig,
)
from strategies.stepped_trailing_stop_partial_profit.strategy import (
    advance_profit_stage,
    long_exit_reason,
)


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = SteppedTrailingStopPartialProfitConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL",
            ),
            sl_points=100,
            tp1_points=100,
            tp2_points=200,
            tp3_points=300,
        )
        strategy = SteppedTrailingStopPartialProfit(config)
        self.assertEqual(strategy._stop_offset_points(), -100)

    def test_stage_advances_only_once_per_bar(self) -> None:
        self.assertEqual(advance_profit_stage(1, 250.0, 100, 200), 2)
        self.assertEqual(advance_profit_stage(2, 250.0, 100, 200), 3)
        self.assertEqual(advance_profit_stage(3, 500.0, 100, 200), 3)

    def test_long_exit_uses_assumed_intrabar_path(self) -> None:
        self.assertEqual(long_exit_reason(108.0, 112.0, 98.0, 100.0, 110.0), "target")
        self.assertEqual(long_exit_reason(102.0, 112.0, 98.0, 100.0, 110.0), "stop")
        self.assertIsNone(long_exit_reason(105.0, 109.0, 101.0, 100.0, 110.0))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = SteppedTrailingStopPartialProfitConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            sl_points=strategy_values["sl_points"],
            tp1_points=strategy_values["tp1_points"],
            tp2_points=strategy_values["tp2_points"],
            tp3_points=strategy_values["tp3_points"],
            warmup_days=strategy_values["warmup_days"],
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertLess(config.tp1_points, config.tp2_points)
        self.assertLess(config.tp2_points, config.tp3_points)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.stepped_trailing_stop_partial_profit import strategy as _module
from strategies.stepped_trailing_stop_partial_profit.strategy import SteppedTrailingStopPartialProfit as _Strategy
from strategies.stepped_trailing_stop_partial_profit.strategy import SteppedTrailingStopPartialProfitConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_INSTRUMENT = "X.BINANCE"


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


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, price=100.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, price)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=price)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    price = 100.0
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0), price=price)
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0), price=price)
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (price * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "stepped-trailing-stop-partial-profit"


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
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [{'order_fraction': 0.5}, {'max_total_exposure_fraction': 1.5}, {'leverage': 0.5}, {'tp2_points': 50}])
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
        assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue.get("default_leverage", 1.0) == strategy.config.leverage
            assert venue["starting_balance"] == strategy.config.initial_capital
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    # Source sizing mapping (see the order_fraction description in the manifest).
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.00075065)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ('sl_points',):
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- behaviour stubs -----------------------------------------------------------------


def _vbar(high=100.1, low=99.9, close=100.0, open_=100.0, ts=0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=ts, ts_init=ts)


def _base_stub(methods, *, long=False, short=False, avg=100.0, record=True, pending=False, **attrs):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg, quantity=10.0)] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT})
    stub = _NS(
        id="S-1", config=cfg,
        instrument=_NS(price_increment=0.01, make_qty=lambda raw, round_down: raw),
        signal_bar_type="BT",
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        order_factory=_NS(market=lambda **kw: kw),
        submit_order=lambda order: calls.append(("submit", order)),
        _exit_pending=False, _deferred_entry=None, **attrs,
    )
    stub._enter = lambda side, *a, **k: (calls.append(("enter", side)), True)[1]
    for name in methods:
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


_ENTRY = {"long": True, "short": False, "exit_long": False, "exit_short": False}
_EXIT = {"long": False, "short": False, "exit_long": True, "exit_short": False}
_NONE = {"long": False, "short": False, "exit_long": False, "exit_short": False}


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


_BOUND = ('on_bar', '_restore_entry', '_stop_offset_points', '_reset_position_state', '_latch_exit',
          '_has_pending', '_is_flat')


def _stub(crossed=False, **kw):
    stub, calls, st = _base_stub(_BOUND, **kw)
    stub.instrument.price_increment = _NS(as_double=lambda: 0.01)
    stub.crossed = crossed
    stub._update_crossover = lambda close: stub.crossed
    stub._submit_entry = lambda price: calls.append(("enter", _Side.BUY))
    stub._entry_price, stub._stage, stub._exit_requested = None, 0, False
    return stub, calls, st


def test_flat_crossover_enters():
    stub, calls, _ = _stub(True)
    stub.on_bar(_vbar())
    assert calls == [("enter", _Side.BUY)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(True, pending=True)
    stub.on_bar(_vbar())
    assert not _entries(calls)


def test_open_position_does_not_add():
    stub, calls, _ = _stub(True, long=True)
    stub.on_bar(_vbar())
    assert calls == []


def test_restart_rebuilds_initial_stop_from_actual_fill():
    stub, calls, _ = _stub(False, long=True, avg=100.0)
    stub.on_bar(_vbar(open_=100.0, high=100.5, low=99.01, close=100.0))
    assert calls == [] and stub._entry_price == 100.0 and stub._stage == 1


def test_restart_without_record_is_closed():
    stub, calls, _ = _stub(False, long=True, record=False)
    stub.on_bar(_vbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_initial_stop_latches_until_flat():
    # 100 ticks x 0.01 below the 100.0 fill.
    stub, calls, state = _stub(False, long=True, avg=100.0)
    stub.on_bar(_vbar(open_=100.0, high=100.5, low=99.01, close=100.0))
    assert calls == []
    stub.crossed = True
    stub.on_bar(_vbar(open_=100.0, high=100.5, low=99.0, close=99.5))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, positions=[], pending=True)
    stub.on_bar(_vbar())
    assert stub._exit_pending and not _entries(calls)
    state["pending"] = False
    stub.on_bar(_vbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_final_target_closes_reduce_only():
    stub, calls, _ = _stub(False, long=True, avg=100.0)
    stub.on_bar(_vbar(open_=100.0, high=103.0, low=99.9, close=102.0))
    assert calls == [("cancel",), ("close", True)]


def test_entry_goes_through_sizing():
    stub, calls, _ = _stub(True)
    stub._submit_entry = _MethodType(_Strategy._submit_entry, stub)
    stub._qty = lambda price: None
    stub.on_bar(_vbar())
    assert calls == []
    stub._qty = lambda price: 1.0
    stub.on_bar(_vbar())
    assert calls[-1][0] == "submit" and calls[-1][1]["order_side"] == _Side.BUY

if __name__ == "__main__":
    unittest.main()
