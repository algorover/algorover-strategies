import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.quadratic_fitting_trading_signals import QuadraticFittingTradingSignals
from strategies.quadratic_fitting_trading_signals import QuadraticFittingTradingSignalsConfig
from strategies.quadratic_fitting_trading_signals.strategy import _QuadraticSignalEngine
from strategies.quadratic_fitting_trading_signals.strategy import _pine_period
from strategies.quadratic_fitting_trading_signals.strategy import detect_center_pivots


class QuadraticFittingTradingSignalsTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = QuadraticFittingTradingSignalsConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            fit_length=30,
            pivot_width=6,
            max_pyramid_legs=5,
            warmup_days=3,
        )
        strategy = QuadraticFittingTradingSignals(config)
        self.assertEqual(config.fit_length, 30)
        self.assertEqual(config.pivot_width, 6)
        self.assertEqual(config.max_pyramid_legs, 5)
        self.assertIsNotNone(strategy)

    def test_center_pivots_preserve_buy_and_sell_direction(self) -> None:
        upper = [1.0, 2.0, 3.0, 10.0, 4.0, 3.0, 2.0, 1.0]
        lower = [9.0, 8.0, 7.0, 1.0, 6.0, 7.0, 8.0, 9.0]
        self.assertEqual(_pine_period(6), 4)
        self.assertEqual(detect_center_pivots(upper, lower, 6), (True, True))
        self.assertEqual(detect_center_pivots(upper[:-1], lower[:-1], 6), (False, False))

    def test_numeric_engine_warms_up_without_external_state(self) -> None:
        engine = _QuadraticSignalEngine(fit_length=30, pivot_width=6)
        results = []
        for index in range(45):
            high = 100.0 + index * 0.5 + (index % 5)
            low = high - 2.0 - (index % 3) * 0.1
            results.append(engine.update(high, low))
        self.assertEqual(results[:29], [(False, False)] * 29)
        self.assertEqual(len(results), 45)
        self.assertTrue(all(isinstance(value, bool) for result in results for value in result))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy_payload = dict(payload["strategy"])
        instrument_id = InstrumentId.from_str(strategy_payload.pop("instrument_id"))
        bar_type = BarType.from_str(strategy_payload.pop("bar_type"))
        config = QuadraticFittingTradingSignalsConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            **strategy_payload,
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, config.fit_length + config.pivot_width + 1)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.quadratic_fitting_trading_signals import strategy as _module
from strategies.quadratic_fitting_trading_signals.strategy import QuadraticFittingTradingSignals as _Strategy
from strategies.quadratic_fitting_trading_signals.strategy import QuadraticFittingTradingSignalsConfig as _Config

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
    assert event["strategy_slug"] == "quadratic-fitting-trading-signals"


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
    {'order_fraction': 0.01},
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


# --- pyramid legs, exits, latch and reversal -----------------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTRUMENT = "X.BINANCE"


class _Engine:
    def __init__(self):
        self.flags = (False, False)

    def update(self, high, low):
        return self.flags


def _qstub(*, long=False, short=False, avg=100.0, legs=0, record=True, pending=False):
    calls = []
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT})
    budget = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    qty = legs * budget / avg
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg, quantity=qty)] if (long or short) and record else []}
    stub = _NS(
        id="S-1", config=cfg, instrument=_NS(multiplier=1.0), signal_bar_type="BT", _engine=_Engine(),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False, _deferred_entry=None,
    )
    stub._enter = lambda side, price: (calls.append(("enter", side)), True)[1]
    for name in ("_risk_exit_hit", "_flip", "on_position_closed", "_latch_exit", "_is_flat",
                 "_has_pending", "on_bar", "_open_legs", "_leg_budget"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _vbar(high=100.5, low=99.5, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close))


def _run(stub, direction, bar=None):
    stub._engine.flags = (direction == 1, direction == -1)
    stub.on_bar(bar or _vbar())


def test_flat_signal_enters_one_leg():
    stub, calls, _ = _qstub()
    _run(stub, 1)
    assert calls == [("enter", _Side.BUY)]


def test_last_allowed_leg_succeeds_and_next_leg_is_rejected():
    stub, calls, _ = _qstub(long=True, legs=4)
    _run(stub, 1)
    assert calls == [("enter", _Side.BUY)]
    stub, calls, _ = _qstub(long=True, legs=5)
    _run(stub, 1)
    assert calls == []


def test_pyramid_legs_bounded_by_static_envelope_invariant():
    cfg = _v3_preset()["strategy"]
    assert cfg["order_fraction"] * cfg["max_pyramid_legs"] <= cfg["max_total_exposure_fraction"]
    with pytest.raises(ValueError):
        _Strategy(_v3_config(max_pyramid_legs=7))


def test_both_flags_prefer_short():
    stub, calls, _ = _qstub()
    stub._engine.flags = (True, True)
    stub.on_bar(_vbar())
    assert calls == [("enter", _Side.SELL)]


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _qstub(short=True, legs=3)
    _run(stub, 1)
    assert calls == [("close", True)]
    assert stub._deferred_entry[0] == _Side.BUY
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))  # still short in cache -> no entry
    assert ("enter", _Side.BUY) not in calls
    stub._deferred_entry = (_Side.BUY, 100.0)
    state.update(long=False, short=False, positions=[])
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))
    assert calls[-1] == ("enter", _Side.BUY)


def test_stop_loss_from_actual_fill_latches_reduce_only_close():
    stub, calls, state = _qstub(long=True, legs=2, avg=100.0)
    _run(stub, 0, _vbar(low=95.01))
    assert calls == []
    _run(stub, 1, _vbar(low=95.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, short=False, positions=[], pending=True)
    _run(stub, 1)
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, 1)
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_stop_loss():
    stub, calls, _ = _qstub(short=True, legs=1, avg=100.0)
    _run(stub, 0, _vbar(high=105.0, low=99.9))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _qstub(long=True, record=False)
    _run(stub, 0)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_with_record_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _qstub(long=True, legs=1, avg=200.0)
    _run(stub, 0, _vbar(high=200.5, low=190.5, close=200.0))
    assert calls == []
    _run(stub, 0, _vbar(high=200.5, low=190.0, close=200.0))
    assert calls == [("cancel",), ("close", True)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _qstub(pending=True)
    _run(stub, 1)
    assert calls == []
