import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.discovery import resolve_strategy
from strategies.momentum_reversal_eom import MomentumReversalEom, MomentumReversalEomConfig
from strategies.momentum_reversal_eom.strategy import (
    ease_of_movement_value,
    eom_state,
    reversal123_state,
)


def _bar(
    bar_type: BarType,
    *,
    high: float,
    low: float,
    close: float,
    volume: float,
    ts: int,
) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str(f"{volume:.4f}"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = MomentumReversalEomConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            stochastic_period=14,
            stochastic_k_smoothing=1,
            stochastic_d_period=3,
            stochastic_level=50.0,
            eom_buy_zone=4000.0,
            eom_sell_zone=-4000.0,
            trade_reverse=False,
        )
        self.strategy = MomentumReversalEom(self.config)

    def test_fmz_source_defaults_are_constructible(self) -> None:
        self.assertEqual(self.config.stochastic_period, 14)
        self.assertEqual(self.config.stochastic_k_smoothing, 1)
        self.assertEqual(self.config.stochastic_d_period, 3)
        self.assertEqual(self.config.stochastic_level, 50.0)
        self.assertEqual(self.config.eom_buy_zone, 4000.0)
        self.assertEqual(self.config.eom_sell_zone, -4000.0)
        self.assertFalse(self.config.trade_reverse)

    def test_source_signal_helpers_preserve_sticky_states(self) -> None:
        self.assertEqual(
            reversal123_state((8.0, 9.0, 10.0), fast=60.0, slow=70.0, level=50.0, previous=0),
            1,
        )
        self.assertEqual(
            reversal123_state((9.0, 9.0, 9.0), fast=60.0, slow=70.0, level=50.0, previous=1),
            1,
        )
        value = ease_of_movement_value(
            high=14.0,
            low=2.0,
            volume=100.0,
            prior_half_range=3.0,
            older_half_range=2.0,
        )
        self.assertAlmostEqual(value, 240000.0)
        self.assertEqual(eom_state(value, buy_zone=4000.0, sell_zone=-4000.0, previous=0), 1)
        self.assertEqual(eom_state(0.0, buy_zone=4000.0, sell_zone=-4000.0, previous=1), 1)

    def test_numeric_bar_path_reaches_a_signal(self) -> None:
        result = None
        for index in range(20):
            center = 100.0 + index
            width = 2.0 + (index % 4)
            result = self.strategy._advance(
                _bar(
                    self.bar_type,
                    high=center + width,
                    low=center - width,
                    close=center,
                    volume=100.0,
                    ts=index,
                ),
                trade=False,
            )
        self.assertIn(result, (-1, 0, 1))

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        market = payload["backtest"]["markets"][0]
        self.assertEqual(strategy["instrument_id"], market["instrument_id"])
        self.assertEqual(strategy["bar_type"], market["bar_type"])
        self.assertTrue(strategy["bar_type"].startswith(f"{strategy['instrument_id']}-"))
        self.assertGreater(strategy["stochastic_period"], 0)
        self.assertGreater(strategy["eom_buy_zone"], strategy["eom_sell_zone"])
        MomentumReversalEomConfig(
            instrument_id=InstrumentId.from_str(strategy.pop("instrument_id")),
            bar_type=BarType.from_str(strategy.pop("bar_type")),
            **strategy,
        )

    def test_local_discovery(self) -> None:
        resolved = resolve_strategy(
            "momentum_reversal_eom",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(resolved.strategy_cls, MomentumReversalEom)
        self.assertIs(resolved.config_cls, MomentumReversalEomConfig)


if __name__ == "__main__":
    unittest.main()


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest as _pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide as _Side
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.momentum_reversal_eom import strategy as _module

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.MomentumReversalEom
_CFG = _module.MomentumReversalEomConfig
_SLUG = "momentum-reversal-eom"
_INSTRUMENT = "X.BINANCE"


def _preset(name: str = "default") -> dict:
    return _json.loads((_PACKAGE / f"configs/{name}.json").read_text())


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return _CFG(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _CLS._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    base = {"initial_capital": 100000.0, "order_fraction": 0.3, "max_equivalent_leverage": 5.0,
            "max_total_exposure_fraction": 1.0}
    one = _size(_sizing_stub(leverage=1.0, **base))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, **base))
    _event(capsys)
    expected = 100000.0 * 0.3 / (100.0 * 2.0)
    assert float(one) == _pytest.approx(expected, abs=0.01)
    assert float(two) == _pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG
    preset_qty = _size(_sizing_stub())
    _event(capsys)
    preset_expected = cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"] / 200.0
    assert float(preset_qty) == _pytest.approx(preset_expected, abs=0.01)


@_pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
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


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _CLS(_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert strategy.config.initial_capital == venue["starting_balance"]
            assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    allowed = {"name", "path", "role", "value_source", "editable", "value_type", "unit",
               "constraints", "description"}
    for definition in definitions.values():
        assert set(definition) <= allowed
        assert definition["value_type"] in {"number", "integer", "boolean", "string"}
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(item) <= 256 for item in manifest["limitations"] + manifest["capabilities"])


def _vbar(high=101.0, low=99.0, close=100.0, open_=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=0)

_STOP_PCT = _preset()["strategy"]["stop_loss_pct"]
_LONG = 1
_SHORT = -1
_NONE = None


def _run(stub, desired, bar=None):
    def advance(b, trade):
        # Mirrors the source _advance: a state change trades only without pending orders.
        if trade and desired is not None and not stub._has_pending():
            stub._rebalance(desired, 100.0)
        return desired
    stub._advance = advance
    stub.on_bar(bar or _vbar(high=100.5, low=99.5))


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _config()
    fields = {k: getattr(full, k) for k in full.__struct_fields__}
    fields.update(instrument_id=_INSTRUMENT, bar_type="BT")
    stub = _NS(
        id="S-1", config=_NS(**fields), instrument=_NS(multiplier=1.0), signal_bar_type="BT",
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only=False: calls.append(("close", reduce_only)),
        order_factory=_NS(market=lambda **kw: kw),
        submit_order=lambda order: calls.append(("enter", order["order_side"])),
        _qty=lambda price: 1.0, _exit_pending=False, _deferred_entry=None,
    )
    for name in ("_has_pending", "_latch_exit", "_reverse", "_stop_hit", "_enter", "_rebalance", "_risk_exit", "on_bar", "on_position_closed"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    return stub, calls, state


def _flat(state):
    state.update(long=False, short=False, positions=[])


def test_v3_flat_signal_enters_and_pending_blocks():
    stub, calls, _ = _stub()
    _run(stub, _LONG)
    assert calls == [("enter", _Side.BUY)]
    stub, calls, _ = _stub()
    _run(stub, _SHORT)
    assert calls == [("enter", _Side.SELL)]
    stub, calls, _ = _stub(pending=True)
    _run(stub, _LONG)
    assert not [c for c in calls if c[0] == "enter"]


def test_v3_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _stub(short=True)
    _run(stub, _LONG)
    assert calls == [("close", True)]
    assert stub._deferred_entry[0] == _Side.BUY
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))  # still short -> no entry
    assert ("enter", _Side.BUY) not in calls
    stub._deferred_entry = (_Side.BUY, 100.0)
    _flat(state)
    state["pending"] = True
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))  # pending order -> no entry
    assert ("enter", _Side.BUY) not in calls
    stub._deferred_entry = (_Side.BUY, 100.0)
    state["pending"] = False
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))
    assert calls[-1] == ("enter", _Side.BUY)


def test_v3_loss_exit_from_actual_fill_latches_reduce_only_close():
    pct = _STOP_PCT
    stub, calls, state = _stub(long=True, avg=100.0)
    _run(stub, _NONE, _vbar(low=100.0 - pct + 0.01, high=100.0))
    assert calls == []
    _run(stub, _LONG, _vbar(low=100.0 - pct, high=100.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(state)
    state["pending"] = True
    _run(stub, _LONG)
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, _LONG)
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_v3_short_loss_exit():
    pct = _STOP_PCT
    stub, calls, _ = _stub(short=True, avg=100.0)
    _run(stub, _NONE, _vbar(high=100.0 + pct - 0.01, low=100.0))
    assert calls == []
    _run(stub, _NONE, _vbar(high=100.0 + pct, low=100.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_v3_restart_position_rebuilds_stop_from_avg_px_open():
    pct = _STOP_PCT
    stub, calls, _ = _stub(long=True, avg=200.0)
    _run(stub, _NONE, _vbar(low=200.0 * (1 - pct / 100.0) + 0.5, high=201.0, close=199.0))
    assert calls == []
    _run(stub, _NONE, _vbar(low=200.0 * (1 - pct / 100.0), high=201.0, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_v3_restart_position_without_record_is_closed_by_latch():
    stub, calls, _ = _stub(long=True, record=False)
    _run(stub, _NONE)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_v3_disagreement_close_latches_without_entry():
    stub, calls, _ = _stub(long=True)
    _run(stub, 0)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


@_pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 150.0},
])
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _CLS(_config(**overrides))
