import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.rsi_dual_track_breakthrough import (
    RsiDualTrackBreakthrough,
    RsiDualTrackBreakthroughConfig,
)
from strategies.rsi_dual_track_breakthrough.strategy import (
    _WilderAtr,
    evaluate_signal_conditions,
)


class RsiDualTrackBreakthroughTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = RsiDualTrackBreakthroughConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            target_profit_mode=False,
            reward_ratio=3.0,
            trailing_stop_enabled=True,
            atr_length=26,
            atr_multiplier=2.0,
            rsi_slow_length=14,
            rsi_fast_length=10,
            rsi_low=40.0,
            rsi_high=70.0,
        )
        strategy = RsiDualTrackBreakthrough(config)
        self.assertEqual(strategy.config.reward_ratio, 3.0)
        self.assertEqual(strategy.config.atr_multiplier, 2.0)

    def test_source_signal_direction_and_boundaries(self):
        self.assertEqual(evaluate_signal_conditions(40.0, 39.0, 40.0, 70.0), (True, False))
        self.assertEqual(evaluate_signal_conditions(70.0, 71.0, 40.0, 70.0), (False, True))
        self.assertEqual(evaluate_signal_conditions(40.0, 40.0, 40.0, 70.0), (False, False))

    def test_wilder_atr_seed_and_recursive_update(self):
        atr = _WilderAtr(3)
        atr.update(11.0, 9.0, 10.0)
        atr.update(13.0, 10.0, 12.0)
        atr.update(15.0, 11.0, 14.0)
        self.assertTrue(atr.initialized)
        self.assertAlmostEqual(atr.value, 3.0)
        atr.update(16.0, 13.0, 15.0)
        self.assertAlmostEqual(atr.value, 3.0)

    def test_recommended_preset_is_loadable_and_consistent(self):
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]
        config = RsiDualTrackBreakthroughConfig(
            instrument_id=InstrumentId.from_str(strategy_values.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_values.pop("bar_type")),
            **strategy_values,
        )
        self.assertLess(config.rsi_low, config.rsi_high)
        market = preset["backtest"]["markets"][0]
        self.assertTrue(market["bar_type"].startswith(f"{market['instrument_id']}-"))


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import MethodType as _MethodType, SimpleNamespace as _NS  # noqa: E402
from unittest.mock import patch as _patch  # noqa: E402

import pytest as _pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from strategies.rsi_dual_track_breakthrough import strategy as _module  # noqa: E402

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.RsiDualTrackBreakthrough
_CFG = _module.RsiDualTrackBreakthroughConfig
_SLUG = "rsi-dual-track-breakthrough"
_SIZER = "_quantity"
_LEGACY_NOTIONAL = 0.000611
_STOP_PARAMS = ["stop_loss_pct", "atr_multiplier"]
_INVALID = [{'order_fraction': 0.001}, {'max_total_exposure_fraction': 1.5}, {'leverage': 0.5}, {'stop_loss_pct': 0.05}, {'atr_multiplier': 0.001}]


def _preset() -> dict:
    return _json.loads((_PACKAGE / "configs/default.json").read_text())


_INSTRUMENT = _preset()["strategy"]["instrument_id"]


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
    snapshot = _NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = getattr(_CLS, _SIZER)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    capital = max(cfg["initial_capital"], 1000.0 / cfg["order_fraction"])
    one = _size(_sizing_stub(initial_capital=capital, leverage=1.0, max_equivalent_leverage=5.0,
                             max_total_exposure_fraction=1.0), equity=capital)
    event = _event(capsys)
    two = _size(_sizing_stub(initial_capital=capital, leverage=2.0, max_equivalent_leverage=5.0,
                             max_total_exposure_fraction=1.0), equity=capital)
    _event(capsys)
    expected = capital * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == _pytest.approx(expected, abs=0.01)
    assert float(two) == _pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG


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
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(_LEGACY_NOTIONAL)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in _STOP_PARAMS:
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


@_pytest.mark.parametrize("overrides", _INVALID)
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _CLS(_config(**overrides))


def _value(v):
    return _NS(as_double=lambda: v)


def _market_bar(high=101.0, low=99.0, close=100.0, open_=None, volume=1.0, ts_event=0, bar_type=None):
    return _NS(bar_type=bar_type or _BarType.from_str(_preset()["strategy"]["bar_type"]),
               high=_value(high), low=_value(low), close=_value(close),
               open=_value(close if open_ is None else open_), volume=_value(volume),
               ts_event=ts_event)


def _orders(calls):
    return [c for c in calls if c[0] in ("enter", "close", "cancel")]


def _stub(*, long=False, pending=False, avg=100.0, values=(0.2, 0.1, 1.0), entry=None,
          stop=0.0, buffer=0.0):
    calls = []
    state = {"long": long, "pending": pending}
    cfg = _config()
    stub = _NS(
        id="S-1", instrument=object(), config=cfg,
        portfolio=_NS(is_net_long=lambda i: state["long"]),
        cache=_NS(orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: [],
                  positions_open=lambda **kw: ([_NS(avg_px_open=avg)]
                                               if state["long"] and avg is not None else [])),
        _exit_pending=False, _entry_price=entry, _trailing_buffer=buffer,
        _stop_loss_price=stop, _bars_since_entry=0,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_latch_exit", "_backstop_hit", "_has_pending", "_clear_position_state"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    stub._update_indicators = lambda bar: values
    stub._submit_entry = lambda price: calls.append(("enter", price)) or True
    return stub, calls, state


_IID = _config().instrument_id


def test_v3_flat_entry_goes_through_sizing_path_and_records_trail():
    stub, calls, _ = _stub()
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == [("enter", 100.0)]
    assert stub._entry_price == 100.0 and stub._stop_loss_price == 100.0 - 2.0
    stub, calls, _ = _stub(pending=True)
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == []


def test_v3_trailing_stop_latches_reduce_only_close():
    stub, calls, _ = _stub(long=True, entry=100.0, stop=99.0, buffer=2.0)
    _CLS.on_bar(stub, _market_bar(close=99.5, low=99.4))
    assert _orders(calls) == [] and stub._stop_loss_price == 99.0
    _CLS.on_bar(stub, _market_bar(close=99.0, low=98.9))
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]
    assert stub._exit_pending is True and stub._entry_price is None


def test_v3_percent_backstop_from_average_fill():
    stub, calls, _ = _stub(long=True, entry=100.0, stop=10.0, buffer=90.0)
    _CLS.on_bar(stub, _market_bar(low=92.01, close=95.0))
    assert _orders(calls) == []
    _CLS.on_bar(stub, _market_bar(low=92.0, close=95.0))
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]


def test_v3_restart_long_without_entry_state_is_closed():
    stub, calls, _ = _stub(long=True, entry=None, values=None)
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]
    assert stub._exit_pending is True


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(pending=True)
    stub._exit_pending = True
    _CLS.on_bar(stub, _market_bar())
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _CLS.on_bar(stub, _market_bar())
    assert stub._exit_pending is False
    assert _orders(calls)[-1] == ("enter", 100.0)

if __name__ == "__main__":
    unittest.main()
