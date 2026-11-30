import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.momentum_oscillation_trading_strategy import (
    MomentumOscillationTradingStrategy,
    MomentumOscillationTradingStrategyConfig,
)
from strategies.momentum_oscillation_trading_strategy.strategy import (
    crossing_signals,
    exit_signal,
)


class MomentumOscillationTradingStrategyTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = MomentumOscillationTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"
            ),
            length=20,
            mult=2.0,
            target_percent=0.5,
            stop_loss_percent=95.0,
        )
        strategy = MomentumOscillationTradingStrategy(config)
        self.assertEqual(strategy.config.length, 20)
        self.assertEqual(strategy.config.mult, 2.0)
        self.assertEqual(strategy.config.target_percent, 0.5)
        self.assertEqual(strategy.config.stop_loss_percent, 95.0)

    def test_crossing_direction_matches_source(self) -> None:
        self.assertEqual(crossing_signals(99.0, 100.0, 101.0, 100.0), (True, False))
        self.assertEqual(crossing_signals(101.0, 100.0, 99.0, 100.0), (False, True))
        self.assertEqual(crossing_signals(100.0, 100.0, 101.0, 100.0), (False, False))

    def test_percentage_exits_match_source(self) -> None:
        self.assertTrue(exit_signal(OrderSide.BUY, 100.5, 100.0, 0.5, 95.0))
        self.assertTrue(exit_signal(OrderSide.BUY, 5.0, 100.0, 0.5, 95.0))
        self.assertTrue(exit_signal(OrderSide.SELL, 99.5, 100.0, 0.5, 95.0))
        self.assertTrue(exit_signal(OrderSide.SELL, 195.0, 100.0, 0.5, 95.0))
        self.assertFalse(exit_signal(OrderSide.BUY, 100.4, 100.0, 0.5, 95.0))
        self.assertFalse(exit_signal(OrderSide.SELL, 99.6, 100.0, 0.5, 95.0))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = MomentumOscillationTradingStrategyConfig(
            instrument_id=InstrumentId.from_str(values["instrument_id"]),
            bar_type=BarType.from_str(values["bar_type"]),
            length=values["length"],
            mult=values["mult"],
            target_percent=values["target_percent"],
            stop_loss_percent=values["stop_loss_percent"],
            warmup_days=values["warmup_days"],
            stop_loss_pct=values["stop_loss_pct"],
            initial_capital=values["initial_capital"],
            leverage=values["leverage"],
            order_fraction=values["order_fraction"],
            max_equivalent_leverage=values["max_equivalent_leverage"],
            max_total_exposure_fraction=values["max_total_exposure_fraction"],
        )
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))
        self.assertGreater(config.length, 0)
        self.assertGreater(config.target_percent, 0.0)
        self.assertGreater(config.stop_loss_percent, 0.0)

    def test_local_discovery(self) -> None:
        descriptor = resolve_strategy(
            "momentum_oscillation_trading_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, MomentumOscillationTradingStrategy)
        self.assertIs(descriptor.config_cls, MomentumOscillationTradingStrategyConfig)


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

from strategies.momentum_oscillation_trading_strategy import strategy as _module

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.MomentumOscillationTradingStrategy
_CFG = _module.MomentumOscillationTradingStrategyConfig
_SLUG = "momentum-oscillation-trading-strategy"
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
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(0.00075065)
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


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, signals=(True, False)):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _config()
    fields = {k: getattr(full, k) for k in full.__struct_fields__}
    fields.update(instrument_id=_INSTRUMENT)
    stub = _NS(
        id="S-1", config=_NS(**fields), instrument=object(), signal_bar_type="BT",
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only=False: calls.append(("close", reduce_only)),
        order_factory=_NS(market=lambda **kw: kw),
        submit_order=lambda order: calls.append(("enter", order["order_side"])),
        _qty=lambda price: 1.0, _exit_pending=False,
        _advance=lambda bar, trade=True: state.get("signals", signals),
    )
    for name in ("_has_pending", "_latch_exit", "_exit_hit", "_enter", "on_bar"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    return stub, calls, state


def test_v3_entries_only_from_flat_without_pending():
    stub, calls, _ = _stub()
    stub.on_bar(_vbar())
    assert calls == [("enter", _Side.BUY)]
    stub, calls, _ = _stub(signals=(False, True))
    stub.on_bar(_vbar())
    assert calls == [("enter", _Side.SELL)]
    stub, calls, _ = _stub(pending=True)
    stub.on_bar(_vbar())
    assert calls == []
    stub, calls, _ = _stub(short=True, signals=(True, False))
    stub.on_bar(_vbar(high=100.2, low=99.9, close=100.0))
    assert calls == []


def test_v3_source_target_uses_actual_fill_and_latches():
    stub, calls, _ = _stub(long=True, avg=100.0, signals=None)
    stub.on_bar(_vbar(high=100.6, low=99.9, close=100.49))
    assert calls == []
    stub.on_bar(_vbar(high=100.6, low=99.9, close=100.5))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_v3_added_stop_from_actual_fill_latches_until_flat():
    stub, calls, state = _stub(long=True, avg=100.0, signals=None)
    stub.on_bar(_vbar(high=100.2, low=100.0 - _PCT + 0.01, close=100.0))
    assert calls == []
    stub.on_bar(_vbar(high=100.2, low=100.0 - _PCT, close=100.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, positions=[], pending=True, signals=(True, False))
    stub.on_bar(_vbar())
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    stub.on_bar(_vbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_v3_short_stop():
    stub, calls, _ = _stub(short=True, avg=100.0, signals=None)
    stub.on_bar(_vbar(high=100.0 + _PCT - 0.01, low=100.0, close=100.2))
    assert calls == []
    stub.on_bar(_vbar(high=100.0 + _PCT, low=100.0, close=100.2))
    assert calls == [("cancel",), ("close", True)]


def test_v3_restart_position_rebuilds_stop_from_avg_px_open_or_is_closed():
    stub, calls, _ = _stub(long=True, avg=200.0, signals=None)
    stub.on_bar(_vbar(high=200.1, low=200.0 * (1 - _PCT / 100.0), close=200.0))
    assert calls == [("cancel",), ("close", True)]
    stub, calls, _ = _stub(long=True, record=False, signals=None)
    stub.on_bar(_vbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


@_pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 150.0},
    {"stop_loss_percent": 0.05},
])
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _CLS(_config(**overrides))
