import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from strategies.supertrend_strategy_tutorial.strategy import (
    SuperTrendStrategyTutorialConfig,
    regime_transition,
    supertrend_directions,
)


PACKAGE_ROOT = Path(__file__).parents[1]


class SuperTrendStrategyTutorialTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = SuperTrendStrategyTutorialConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL",
            period=45,
            factor=3.0,
            warmup_days=1,
            initial_capital=100000.0,
            order_fraction=0.00061133,
        )
        self.assertEqual(config.period, 45)
        self.assertEqual(config.factor, 3.0)
        self.assertEqual(config.order_fraction, 0.00061133)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs/default.json").read_text())
        strategy_values = payload["strategy"]
        SuperTrendStrategyTutorialConfig(**strategy_values)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(strategy_values["instrument_id"], market["instrument_id"])
        self.assertEqual(strategy_values["bar_type"], market["bar_type"])
        self.assertTrue(strategy_values["bar_type"].startswith(strategy_values["instrument_id"] + "-"))
        self.assertFalse(payload["backtest"]["download"])

    def test_signal_helper_detects_both_regime_changes(self) -> None:
        closes = [100.0 + index * 0.4 for index in range(70)]
        closes.extend(128.0 - index * 1.5 for index in range(25))
        closes.extend(92.0 + index * 1.8 for index in range(25))
        highs = [value + 1.0 for value in closes]
        lows = [value - 1.0 for value in closes]
        directions = supertrend_directions(highs, lows, closes, period=10, factor=3.0)
        transitions = [
            regime_transition(directions[: index + 1])
            for index in range(1, len(directions))
        ]
        self.assertIn(-1, transitions)
        self.assertIn(1, transitions)

    def test_signal_helper_rejects_mismatched_ohlc(self) -> None:
        with self.assertRaisesRegex(ValueError, "OHLC input lengths must match"):
            supertrend_directions([1.0], [0.0], [], period=1, factor=3.0)

    def test_local_discovery(self) -> None:
        descriptor = resolve_strategy(
            "supertrend_strategy_tutorial", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.config_cls, SuperTrendStrategyTutorialConfig)
        self.assertEqual(descriptor.strategy_cls.__name__, "SuperTrendStrategyTutorial")


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.supertrend_strategy_tutorial import strategy as _module
from strategies.supertrend_strategy_tutorial.strategy import SuperTrendStrategyTutorial as _Strategy
from strategies.supertrend_strategy_tutorial.strategy import SuperTrendStrategyTutorialConfig as _Config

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
    assert event["strategy_slug"] == "supertrend-strategy-tutorial"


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
    {'order_fraction': 0.001, 'max_total_exposure_fraction': 0.0009},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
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


def test_preset_variants_editable_and_directionality():
    preset = _v3_preset()
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    lev = preset["strategy"]["leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue["default_leverage"] == lev
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["editable"] is True
    for d in manifest["parameter_definitions"]:
        assert set(d) <= {"name", "path", "role", "value_source", "editable", "value_type", "unit",
                          "constraints", "description"}
        assert d["value_type"] in {"number", "integer", "boolean", "string"}
    for text in manifest["limitations"] + manifest["capabilities"]:
        assert len(text) <= 256
    # Source fixed quantity 1 unit at the benchmark median close 61.133.
    cfg = preset["strategy"]
    assert cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"] == pytest.approx(61.133, rel=1e-6)
    assert manifest["execution_profile"]["shorting_required"] is True


# --- exits, latch, restart and reversal behaviour --------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTR = "X-PERP.BINANCE"


def _mbar(high=101.0, low=99.0, close=100.0, open_=None, volume=1.0, ts=10**18):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type=_BT, high=f(high), low=f(low), close=f(close),
               open=f(close if open_ is None else open_), volume=f(volume), ts_event=ts)


_BT = "BT"


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, methods=(), **extra):
    calls = []
    live = {"long": long, "short": short, "pending": pending,
            "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{k: getattr(full, k) for k in full.__struct_fields__})
    cfg.instrument_id = _INSTR
    cfg.bar_type = _BT
    stub = _NS(
        id="S-1", signal_bar_type=_BT, instrument=object(), config=cfg,
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"],
                  orders_open=lambda **kw: [1] if live["pending"] else [],
                  orders_inflight=lambda **kw: []),
        _exit_pending=False, _deferred_entry=None,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price=None, *a, **k: calls.append(("enter", side)),
    )
    for key, value in extra.items():
        setattr(stub, key, value)
    for name in ("_has_pending", "_has_pending_orders", "_latch_exit", "_is_flat", "_entry_price",
                 "on_position_closed", "_stop_hit", *methods):
        if hasattr(_Strategy, name):
            setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _closed():
    return _NS(instrument_id=_INSTR)


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def _tstub(transition, **kw):
    stub, calls, live = _stub(**kw)
    stub._bars = [_mbar(), _mbar()]
    stub.config.period = 1
    stub._submit_entry = lambda side, price: calls.append(("enter", side))
    stub.transition = transition
    return stub, calls, live


def _run(stub, bar=None):
    with _patch.object(_module, "supertrend_directions", return_value=[0, 0]), \
            _patch.object(_module, "regime_transition", return_value=stub.transition):
        _Strategy.on_bar(stub, bar or _mbar())


def test_flat_regime_change_enters():
    stub, calls, _ = _tstub(1)
    _run(stub)
    assert calls == [("enter", _Side.BUY)]
    stub, calls, _ = _tstub(-1)
    _run(stub)
    assert calls == [("enter", _Side.SELL)]


def test_opposing_regime_change_only_closes():
    stub, calls, _ = _tstub(1, short=True)
    _run(stub)
    assert calls == [("close", True)]


def test_same_side_regime_does_not_add():
    stub, calls, _ = _tstub(1, long=True)
    _run(stub)
    assert calls == []


def test_long_stop_from_actual_fill_latches_reduce_only_close():
    stub, calls, live = _tstub(0, long=True)
    _run(stub, _mbar(low=92.01))
    assert calls == []
    stub.transition = 1
    _run(stub, _mbar(low=92.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    _run(stub)
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    _run(stub)
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_stop_at_exact_boundary():
    stub, calls, _ = _tstub(0, short=True)
    _run(stub, _mbar(high=107.99))
    assert calls == []
    _run(stub, _mbar(high=108.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _tstub(0, long=True, avg=200.0)
    _run(stub, _mbar(high=201.0, low=184.01, close=200.0))
    assert calls == []
    _run(stub, _mbar(high=201.0, low=184.0, close=200.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _tstub(0, long=True, record=False)
    _run(stub)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_pending_order_blocks_entry():
    stub, calls, _ = _tstub(1, pending=True)
    _run(stub)
    assert calls == []


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _tstub(0, long=True)
    stub.unsubscribe_bars = lambda bt: calls.append(("unsubscribe",))
    _Strategy.on_stop(stub)
    assert calls == [("cancel",), ("close", True), ("unsubscribe",)]


if __name__ == "__main__":
    unittest.main()
