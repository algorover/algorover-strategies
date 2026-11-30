from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ssl_channel_dual_tranche_profit.strategy import SSLChannelDualTrancheProfit
from strategies.ssl_channel_dual_tranche_profit.strategy import SSLChannelDualTrancheProfitConfig
from strategies.ssl_channel_dual_tranche_profit.strategy import SSLChannelState
from strategies.ssl_channel_dual_tranche_profit.strategy import TranchePosition


INSTRUMENT = InstrumentId.from_str("ETHUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def make_config(**overrides) -> SSLChannelDualTrancheProfitConfig:
    """Build a valid configuration for focused tests."""
    values = {
        "instrument_id": INSTRUMENT,
        "bar_type": BAR_TYPE,
        "ssl_period": 10,
        "atr_period": 14,
        "initial_stop_atr": 1.5,
        "first_target_atr": 1.0,
        "trailing_activation_atr": 2.0,
        "trailing_distance_atr": 1.0,
        "first_tranche_fraction": 0.5,
        "initial_capital": 100000.0,
        "order_fraction": 1.0,
        "warmup_days": 30,
    }
    values.update(overrides)
    return SSLChannelDualTrancheProfitConfig(**values)


class SSLChannelStateTests(unittest.TestCase):
    def test_source_defaults_construct_strategy(self) -> None:
        strategy = SSLChannelDualTrancheProfit(make_config(ssl_period=10, atr_period=14))
        self.assertEqual(strategy.config.ssl_period, 10)
        self.assertEqual(strategy.config.atr_period, 14)
        self.assertEqual(strategy.config.initial_stop_atr, 1.5)
        self.assertEqual(strategy.config.first_target_atr, 1.0)
        self.assertEqual(strategy.config.trailing_activation_atr, 2.0)

    def test_ssl_state_persists_and_flips_in_source_direction(self) -> None:
        state = SSLChannelState(ssl_period=2, atr_period=2)
        self.assertIsNone(state.update(high=10.0, low=8.0, close=9.0))
        self.assertIsNone(state.update(high=9.0, low=7.0, close=7.4))
        self.assertEqual(state.trend, -1)
        self.assertIsNone(state.update(high=10.0, low=8.0, close=9.0))
        self.assertEqual(state.trend, -1)
        self.assertEqual(state.update(high=12.0, low=10.0, close=11.5), "BUY")
        self.assertEqual(state.trend, 1)

    def test_atr_uses_wilder_smoothing(self) -> None:
        state = SSLChannelState(ssl_period=2, atr_period=2)
        state.update(high=11.0, low=9.0, close=10.0)
        state.update(high=13.0, low=10.0, close=12.0)
        self.assertEqual(state.atr, 2.5)
        state.update(high=14.0, low=12.0, close=13.0)
        self.assertEqual(state.atr, 2.25)

    def test_invalid_prices_are_rejected(self) -> None:
        state = SSLChannelState(ssl_period=2, atr_period=2)
        with self.assertRaises(ValueError):
            state.update(high=9.0, low=10.0, close=9.5)


class TranchePositionTests(unittest.TestCase):
    def test_long_takes_half_then_trails_close(self) -> None:
        position = TranchePosition(side="LONG", entry_price=100.0, atr_at_entry=10.0)
        args = {
            "initial_stop_atr": 1.5,
            "first_target_atr": 1.0,
            "trailing_activation_atr": 2.0,
            "trailing_distance_atr": 1.0,
        }
        self.assertEqual(position.update(high=111.0, low=100.0, close=109.0, **args), "TAKE_FIRST")
        self.assertTrue(position.first_tranche_taken)
        self.assertIsNone(position.update(high=123.0, low=101.0, close=121.0, **args))
        self.assertEqual(position.trailing_stop, 111.0)
        self.assertEqual(position.update(high=115.0, low=110.0, close=112.0, **args), "EXIT_ALL")

    def test_short_initial_stop_and_target_are_symmetric(self) -> None:
        stopped = TranchePosition(side="SHORT", entry_price=100.0, atr_at_entry=10.0)
        targeted = TranchePosition(side="SHORT", entry_price=100.0, atr_at_entry=10.0)
        args = {
            "initial_stop_atr": 1.5,
            "first_target_atr": 1.0,
            "trailing_activation_atr": 2.0,
            "trailing_distance_atr": 1.0,
        }
        self.assertEqual(stopped.update(high=116.0, low=99.0, close=105.0, **args), "EXIT_ALL")
        self.assertEqual(targeted.update(high=100.0, low=89.0, close=91.0, **args), "TAKE_FIRST")


class DefaultPresetTests(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = dict(payload["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        strategy = SSLChannelDualTrancheProfit(SSLChannelDualTrancheProfitConfig(**strategy_values))
        market = payload["backtest"]["markets"][0]
        self.assertEqual(strategy.config.instrument_id, InstrumentId.from_str(market["instrument_id"]))
        self.assertEqual(strategy.config.bar_type, BarType.from_str(market["bar_type"]))
        self.assertFalse(payload["backtest"]["download"])


if __name__ == "__main__":
    unittest.main()


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.ssl_channel_dual_tranche_profit import strategy as _module
from strategies.ssl_channel_dual_tranche_profit.strategy import SSLChannelDualTrancheProfit as _Strategy
from strategies.ssl_channel_dual_tranche_profit.strategy import SSLChannelDualTrancheProfitConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "ssl-channel-dual-tranche-profit"


def _v3_preset(name: str = "default") -> dict:
    return _json.loads((_PACKAGE / f"configs/{name}.json").read_text())


def _v3_config(**overrides):
    from nautilus_trader.model.data import BarType as _BarType
    from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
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
        result = _Strategy._position_quantity(stub, 100.0)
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
    assert event["strategy_slug"] == _SLUG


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


@pytest.mark.parametrize("overrides", [{'initial_stop_atr': 0.005}, {'order_fraction': 0.5, 'max_total_exposure_fraction': 0.4}, {'max_total_exposure_fraction': 1.5}])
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
    for name in ('initial_stop_atr',):
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- exits, latch and reversal ------------------------------------------------------

from nautilus_trader.model.enums import OrderSide as _Side

_INSTRUMENT = "X.BINANCE"


def _stub(methods, *, long=False, short=False, avg=100.0, record=True, pending=False,
          qty=1.0, **attrs):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg, quantity=_NS(as_double=lambda: qty))]
             if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT})
    stub = _NS(
        id="S-1", config=cfg, instrument=object(), signal_bar_type="BT",
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"],
                      is_flat=lambda i: not (state["long"] or state["short"])),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False, _deferred_entry=None,
    )
    for key, value in attrs.items():
        setattr(stub, key, value)
    stub._enter = lambda side, price, *a, **k: calls.append(("enter", side))
    for name in methods:
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _flat(state):
    state.update(long=False, short=False, positions=[])


def _closed_event():
    return _NS(instrument_id=_INSTRUMENT)


def _vbar(high=101.0, low=99.0, close=100.0, open_=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=0)


_METHODS = ("_is_opposite_signal", "_take_first_tranche", "_clear_position_state",
            "_latch_exit", "_is_flat", "_has_pending", "_has_pending_orders", "on_bar")
from strategies.ssl_channel_dual_tranche_profit.strategy import TranchePosition


def _mk(state=None, **kw):
    stub, calls, st = _stub(_METHODS, position_state=state, _entry_quantity=None, **kw)
    stub._enter = lambda signal, price: calls.append(("enter", signal))
    stub.instrument = _NS(make_qty=lambda raw, round_down: raw)
    stub.order_factory = _NS(market=lambda **k: _NS(**k))
    stub.submit_order = lambda order: calls.append(("partial", order.reduce_only))
    stub.log = _NS(warning=lambda *a: None)
    return stub, calls, st


def _run(stub, signal, bar=None):
    stub._update_indicator = lambda b: signal
    stub.config.bar_type = "BT"
    stub.on_bar(bar or _vbar())


def _long():
    return TranchePosition(side="LONG", entry_price=100.0, atr_at_entry=2.0)


def test_flat_signal_enters():
    stub, calls, _ = _mk()
    _run(stub, "SELL")
    assert calls == [("enter", "SELL")]


def test_open_position_blocks_new_entry():
    stub, calls, _ = _mk(_long(), long=True)
    _run(stub, "BUY", _vbar(high=101.0, low=98.0, close=100.0))
    assert calls == []


def test_atr_stop_latches_reduce_only_close():
    stub, calls, state = _mk(_long(), long=True)
    _run(stub, None, _vbar(high=101.0, low=97.01, close=100.0))
    assert calls == []
    _run(stub, None, _vbar(high=101.0, low=97.0, close=98.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(state)
    state["pending"] = True
    _run(stub, "BUY")
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, "BUY")
    assert not stub._exit_pending and calls[-1] == ("enter", "BUY")


def test_first_tranche_partial_close_is_reduce_only():
    stub, calls, _ = _mk(_long(), long=True)
    stub._entry_quantity = _NS(as_double=lambda: 2.0)
    _run(stub, None, _vbar(high=102.0, low=99.0, close=101.5))
    assert calls == [("partial", True)] and stub.position_state.first_tranche_taken


def test_opposite_signal_exit_latches():
    stub, calls, _ = _mk(_long(), long=True)
    _run(stub, "SELL", _vbar(high=101.0, low=99.0, close=100.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_tranche_state_is_closed():
    stub, calls, _ = _mk(long=True, avg=100.0)
    _run(stub, None)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_pending_order_blocks_entry():
    stub, calls, _ = _mk(pending=True)
    _run(stub, "BUY")
    assert calls == []
