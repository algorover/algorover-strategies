import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.momentum_rsi_trailing_stop import MomentumRsiTrailingStop
from strategies.momentum_rsi_trailing_stop import MomentumRsiTrailingStopConfig


class MomentumRsiTrailingStopTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = MomentumRsiTrailingStopConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL",
            ),
            momentum_length=12,
            rsi_length=14,
            rsi_overbought=70.0,
            rsi_oversold=30.0,
            trailing_activation_pct=0.0,
            trailing_stop_pct=0.0,
        )
        strategy = MomentumRsiTrailingStop(config)
        self.assertEqual(strategy.config.momentum_length, 12)
        self.assertEqual(strategy.config.rsi_length, 14)
        self.assertEqual(strategy.config.trailing_stop_pct, 0.0)

    def test_dual_momentum_direction(self) -> None:
        config = MomentumRsiTrailingStopConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL",
            ),
            momentum_length=2,
            rsi_length=2,
        )
        rising = MomentumRsiTrailingStop(config)
        self.assertEqual(rising._advance_indicators(10.0), (False, False))
        self.assertEqual(rising._advance_indicators(11.0), (False, False))
        self.assertEqual(rising._advance_indicators(13.0), (False, False))
        self.assertEqual(rising._advance_indicators(16.0), (True, False))

        falling = MomentumRsiTrailingStop(config)
        for close in (16.0, 15.0, 13.0):
            falling._advance_indicators(close)
        self.assertEqual(falling._advance_indicators(10.0), (False, True))

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = MomentumRsiTrailingStopConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            **{
                key: value
                for key, value in strategy_values.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        MomentumRsiTrailingStop(config)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(int(config.warmup_days) * 48, int(config.rsi_length))

    def test_discovery_resolves_single_pair(self) -> None:
        descriptor = resolve_strategy(
            "momentum_rsi_trailing_stop",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.config_cls, MomentumRsiTrailingStopConfig)
        self.assertIs(descriptor.strategy_cls, MomentumRsiTrailingStop)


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

from strategies.momentum_rsi_trailing_stop import strategy as _module

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.MomentumRsiTrailingStop
_CFG = _module.MomentumRsiTrailingStopConfig
_SLUG = "momentum-rsi-trailing-stop"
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

_PCT = _preset()["strategy"]["stop_loss_pct"]


def _stub(*, long=False, short=False, avg=100.0, record=True, open_orders=(), rsi=0.5,
          momentum=(False, False), **cfg):
    calls = []
    state = {"long": long, "short": short, "open": list(open_orders), "rsi": rsi,
             "momentum": momentum,
             "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _config(**cfg)
    fields = {k: getattr(full, k) for k in full.__struct_fields__}
    fields.update(instrument_id=_INSTRUMENT, bar_type="BT")
    stub = _NS(
        id="S-1", config=_NS(**fields), signal_bar_type="BT",
        instrument=_NS(price_increment=_NS(as_double=lambda: 0.1), make_price=lambda p: p),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: state["open"],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only=False: calls.append(("close", reduce_only)),
        modify_order=lambda order, trigger_price: calls.append(("modify", trigger_price)),
        order_factory=_NS(market=lambda **kw: {**kw, "type": "market"},
                          stop_market=lambda **kw: {**kw, "type": "stop"}),
        submit_order=lambda order: calls.append((order["type"], order["order_side"])),
        _qty=lambda price: 1.0, _exit_pending=False, _deferred_entry=None, _trail_extreme=None,
        _advance_indicators=lambda close: state["momentum"],
    )
    stub._rsi = _NS(initialized=True)
    stub._rsi.value = rsi
    for name in ("_has_pending", "_latch_exit", "_reverse", "_stop_hit", "_enter", "on_bar",
                 "on_position_closed", "_rsi_entry_side", "_ensure_momentum_stop",
                 "_update_trail_and_check_exit"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    return stub, calls, state


def _bar(high=100.5, low=99.5, close=100.0):
    return _vbar(high=high, low=low, close=close)


def test_v3_default_rsi_scale_sells_whenever_flat_and_not_short():
    # 0-1 scaled RSI against 70/30 levels: the source logic is kept (declared limitation).
    stub, calls, _ = _stub(rsi=0.9)
    stub.on_bar(_bar())
    assert calls == [("cancel",), ("market", _Side.SELL)]
    stub, calls, _ = _stub(short=True, rsi=0.9)
    stub.on_bar(_bar())
    assert calls == [("cancel",)]


def test_v3_rsi_entry_waits_while_stop_entry_pending():
    stub, calls, _ = _stub(rsi=0.1, open_orders=[_NS(side=_Side.BUY)])
    stub.on_bar(_bar())
    assert calls == [("cancel",)]


def test_v3_momentum_stop_entry_only_while_flat():
    stub, calls, _ = _stub(rsi=50.0, momentum=(True, False))
    stub.on_bar(_bar())
    assert calls == [("stop", _Side.BUY)]
    stub, calls, _ = _stub(rsi=50.0, momentum=(True, False), open_orders=[_NS(side=_Side.BUY)])
    stub.on_bar(_bar(high=101.0))
    assert calls == [("modify", 101.1)]
    stub, calls, _ = _stub(long=True, rsi=80.0, momentum=(True, False))
    stub.on_bar(_bar())
    assert calls == [("cancel",)]


def test_v3_rsi_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _stub(long=True, rsi=10.0)
    stub.on_bar(_bar())
    assert calls == [("cancel",), ("close", True)]
    assert stub._deferred_entry[0] == _Side.SELL
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))  # still long -> no entry
    assert ("market", _Side.SELL) not in calls
    stub._deferred_entry = (_Side.SELL, 100.0)
    state.update(long=False, positions=[])
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))
    assert calls[-1] == ("market", _Side.SELL)


def test_v3_loss_exit_from_actual_fill_latches_until_flat():
    stub, calls, state = _stub(long=True, avg=100.0, rsi=50.0)
    stub.on_bar(_bar(high=100.0, low=100.0 - _PCT + 0.01))
    assert calls == [("cancel",)]
    calls.clear()
    stub.on_bar(_bar(high=100.0, low=100.0 - _PCT))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, positions=[], open=[_NS(side=_Side.BUY)], rsi=10.0)
    stub._rsi.value = 10.0
    stub.on_bar(_bar())
    assert stub._exit_pending and not [c for c in calls if c[0] in ("market", "stop")]
    state["open"] = []
    stub.on_bar(_bar())
    assert not stub._exit_pending and calls[-1] == ("market", _Side.SELL)


def test_v3_short_loss_exit_and_trail():
    stub, calls, _ = _stub(short=True, avg=100.0, rsi=10.0)
    stub.on_bar(_bar(high=100.0 + _PCT, low=100.0))
    assert calls == [("cancel",), ("close", True)]
    stub, calls, _ = _stub(long=True, avg=100.0, rsi=50.0, trailing_stop_pct=1.0)
    stub._trail_extreme = 103.0
    stub.on_bar(_bar(high=102.0, low=101.9))
    assert calls == [("cancel",), ("close", True)]


def test_v3_restart_position_rebuilds_stop_from_avg_px_open_or_is_closed():
    stub, calls, _ = _stub(long=True, avg=200.0, rsi=50.0)
    stub.on_bar(_bar(high=200.5, low=200.0 * (1 - _PCT / 100.0), close=199.0))
    assert calls == [("cancel",), ("close", True)]
    stub, calls, _ = _stub(long=True, record=False, rsi=50.0)
    stub.on_bar(_bar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


@_pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 150.0},
    {"trailing_stop_pct": -1.0},
])
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _CLS(_config(**overrides))
