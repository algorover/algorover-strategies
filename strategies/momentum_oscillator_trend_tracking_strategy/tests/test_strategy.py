import json
import unittest
from pathlib import Path
from unittest.mock import Mock

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.momentum_oscillator_trend_tracking_strategy import (
    MomentumOscillatorTrendTrackingStrategy,
    MomentumOscillatorTrendTrackingStrategyConfig,
)
from strategies.momentum_oscillator_trend_tracking_strategy.strategy import (
    _EmaTrail,
    _MomentumRsi,
    _SignalState,
    _static_exit_triggered,
)


class MomentumOscillatorTrendTrackingStrategyTests(unittest.TestCase):
    def test_fmz_source_defaults_are_preserved_by_explicit_config(self):
        config = MomentumOscillatorTrendTrackingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
            ),
        )

        self.assertEqual(config.momentum_rsi_period, 10)
        self.assertEqual(config.momentum_rsi_threshold, 60.0)
        self.assertEqual(config.atr_period, 10)
        self.assertEqual(config.supertrend_factor, 3.0)
        self.assertEqual(config.ema_trail_period, 12)
        self.assertEqual(config.ema_trail_percent, 1.0)
        self.assertEqual(config.order_fraction, 0.5)
        self.assertEqual(config.trade_direction, "BOTH")
        self.assertTrue(config.dynamic_exit)
        self.assertFalse(config.static_exit)
        self.assertEqual(config.static_stop_loss_percent, 5.0)
        self.assertEqual(config.static_take_profit_percent, 10.0)

    def test_momentum_rsi_uses_momentum_changes(self):
        indicator = _MomentumRsi(period=2)

        values = [indicator.update(value) for value in (1.0, 2.0, 4.0, 5.0, 9.0)]

        self.assertEqual(values[-1], 100.0)

    def test_ema_trail_preserves_recursive_source_branch(self):
        trail = _EmaTrail(period=1, percent=10.0)

        self.assertEqual(trail.update(100.0), (100.0, 90.0))
        self.assertEqual(trail.update(120.0), (120.0, 108.0))
        self.assertEqual(trail.update(110.0), (110.0, 108.0))
        self.assertEqual(trail.update(90.0), (90.0, 99.0))

    def test_short_signal_keeps_source_high_rsi_direction(self):
        state = _SignalState(10, 60.0, 10, 3.0, 12, 1.0)
        state._momentum_rsi = Mock(update=Mock(return_value=70.0))
        state._supertrend = Mock(update=Mock(return_value=(120.0, 1)))
        state._ema_trail = Mock(update=Mock(return_value=(90.0, 100.0)))
        state._ema50 = Mock(update=Mock(return_value=90.0))
        state._ema150 = Mock(update=Mock(return_value=100.0))
        state._ema200 = Mock(update=Mock(return_value=110.0))

        snapshot = state.update(high=85.0, low=75.0, close=80.0)

        self.assertFalse(snapshot.long_signal)
        self.assertTrue(snapshot.short_signal)

    def test_static_exit_is_symmetric_for_long_and_short(self):
        self.assertTrue(_static_exit_triggered(OrderSide.BUY, 100.0, 111.0, 99.0, 5.0, 10.0))
        self.assertTrue(_static_exit_triggered(OrderSide.SELL, 100.0, 101.0, 89.0, 5.0, 10.0))
        self.assertFalse(_static_exit_triggered(OrderSide.BUY, 100.0, 109.0, 96.0, 5.0, 10.0))
        self.assertFalse(_static_exit_triggered(OrderSide.SELL, 100.0, 104.0, 91.0, 5.0, 10.0))

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw_config = payload["strategy"]
        strategy_config = MomentumOscillatorTrendTrackingStrategyConfig(
            **{
                **raw_config,
                "instrument_id": InstrumentId.from_str(raw_config["instrument_id"]),
                "bar_type": BarType.from_str(raw_config["bar_type"]),
            },
        )
        market = payload["backtest"]["markets"][0]

        self.assertEqual(str(strategy_config.instrument_id), market["instrument_id"])
        self.assertEqual(str(strategy_config.bar_type), market["bar_type"])
        self.assertEqual(strategy_config.bar_type.instrument_id, strategy_config.instrument_id)
        self.assertGreaterEqual(strategy_config.warmup_days, 200)

    def test_local_discovery_resolves_exact_package_exports(self):
        descriptor = resolve_strategy(
            "momentum_oscillator_trend_tracking_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertIs(
            descriptor.config_cls,
            MomentumOscillatorTrendTrackingStrategyConfig,
        )
        self.assertIs(
            descriptor.strategy_cls,
            MomentumOscillatorTrendTrackingStrategy,
        )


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

from strategies.momentum_oscillator_trend_tracking_strategy import strategy as _module

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.MomentumOscillatorTrendTrackingStrategy
_CFG = _module.MomentumOscillatorTrendTrackingStrategyConfig
_SLUG = "momentum-oscillator-trend-tracking-strategy"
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
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(0.5)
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
    assert definitions["hard_stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(item) <= 256 for item in manifest["limitations"] + manifest["capabilities"])


def _vbar(high=101.0, low=99.0, close=100.0, open_=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=0)

_PCT = _preset()["strategy"]["hard_stop_loss_pct"]
_SNAP = _module._SignalSnapshot


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False,
          snap=_SNAP(True, False, None, 1), **cfg):
    calls = []
    state = {"long": long, "short": short, "pending": pending, "snap": snap,
             "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _config(**cfg)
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
        _update=lambda bar: state["snap"],
    )
    for name in ("_has_pending", "_latch_exit", "_should_exit", "_enter", "on_bar"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    return stub, calls, state


def test_v3_entries_only_from_flat_without_pending():
    stub, calls, _ = _stub()
    stub.on_bar(_vbar())
    assert calls == [("enter", _Side.BUY)]
    stub, calls, _ = _stub(snap=_SNAP(False, True, None, 1))
    stub.on_bar(_vbar())
    assert calls == [("enter", _Side.SELL)]
    stub, calls, _ = _stub(pending=True)
    stub.on_bar(_vbar())
    assert calls == []
    stub, calls, _ = _stub(long=True, snap=_SNAP(True, False, 90.0, -1))
    stub.on_bar(_vbar())
    assert calls == []


def test_v3_dynamic_exit_latches():
    stub, calls, _ = _stub(long=True, snap=_SNAP(False, False, 100.5, 1))
    stub.on_bar(_vbar(close=100.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_v3_hard_stop_from_actual_fill_latches_until_flat():
    stub, calls, state = _stub(long=True, avg=100.0, snap=_SNAP(True, False, None, 1))
    stub.on_bar(_vbar(low=100.0 - _PCT + 0.01))
    assert calls == []
    stub.on_bar(_vbar(low=100.0 - _PCT))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, positions=[], pending=True)
    stub.on_bar(_vbar())
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    stub.on_bar(_vbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_v3_short_hard_stop_and_static_exit_from_actual_fill():
    stub, calls, _ = _stub(short=True, avg=100.0, snap=_SNAP(False, False, None, 1))
    stub.on_bar(_vbar(high=100.0 + _PCT - 0.01))
    assert calls == []
    stub.on_bar(_vbar(high=100.0 + _PCT))
    assert calls == [("cancel",), ("close", True)]
    stub, calls, _ = _stub(long=True, avg=100.0, snap=_SNAP(False, False, None, 1), static_exit=True)
    stub.on_bar(_vbar(low=95.0))
    assert calls == [("cancel",), ("close", True)]


def test_v3_restart_position_rebuilds_stop_from_avg_px_open_or_is_closed():
    stub, calls, _ = _stub(long=True, avg=200.0, snap=_SNAP(False, False, None, 1))
    stub.on_bar(_vbar(high=201.0, low=200.0 * (1 - _PCT / 100.0), close=199.0))
    assert calls == [("cancel",), ("close", True)]
    stub, calls, _ = _stub(long=True, record=False, snap=_SNAP(False, False, None, 1))
    stub.on_bar(_vbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


@_pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.7, "max_total_exposure_fraction": 0.6},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"hard_stop_loss_pct": 0.05},
    {"hard_stop_loss_pct": 150.0},
    {"static_stop_loss_percent": 0.05},
    {"trade_direction": "UP"},
])
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _CLS(_config(**overrides))
