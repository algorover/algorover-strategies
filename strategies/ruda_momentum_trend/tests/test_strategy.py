import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ruda_momentum_trend import RudaMomentumTrend
from strategies.ruda_momentum_trend import RudaMomentumTrendConfig
from strategies.ruda_momentum_trend.strategy import (
    body_ratio,
    daily_entry_signal,
    entry_conditions,
    exit_conditions,
)


class RudaMomentumTrendTests(unittest.TestCase):
    def test_fmz_source_defaults_construct(self):
        config = RudaMomentumTrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            momentum_length=5,
            trend_length=21,
            minimum_body_ratio=0.50,
        )
        strategy = RudaMomentumTrend(config)
        self.assertEqual(int(strategy.config.momentum_length), 5)
        self.assertEqual(int(strategy.config.trend_length), 21)
        self.assertEqual(float(strategy.config.minimum_body_ratio), 0.50)

    def test_entry_conditions_preserve_strict_ema_and_body_filters(self):
        prior_obv = tuple(float(value) for value in range(10))
        self.assertTrue(entry_conditions(101.0, 100.0, 9.0, prior_obv, 0.51, 0.50))
        self.assertFalse(entry_conditions(100.0, 100.0, 9.0, prior_obv, 0.51, 0.50))
        self.assertFalse(entry_conditions(101.0, 100.0, 9.0, prior_obv, 0.50, 0.50))

    def test_obv_must_match_or_exceed_previous_ten_bar_high(self):
        prior_obv = tuple(float(value) for value in range(10))
        self.assertTrue(entry_conditions(2.0, 1.0, 9.0, prior_obv, 0.75, 0.50))
        self.assertFalse(entry_conditions(2.0, 1.0, 8.0, prior_obv, 0.75, 0.50))
        self.assertFalse(entry_conditions(2.0, 1.0, 9.0, prior_obv[:9], 0.75, 0.50))

    def test_body_ratio_handles_full_and_zero_range_bars(self):
        self.assertAlmostEqual(body_ratio(100.0, 110.0, 90.0, 108.0), 0.4)
        self.assertEqual(body_ratio(100.0, 100.0, 100.0, 100.0), 0.0)

    def test_entry_requires_new_day_and_false_to_true_transition(self):
        self.assertTrue(daily_entry_signal(True, False, True))
        self.assertFalse(daily_entry_signal(True, True, True))
        self.assertFalse(daily_entry_signal(True, False, False))
        self.assertFalse(daily_entry_signal(True, None, True))

    def test_exit_conditions_preserve_falling_low_and_close_guards(self):
        self.assertEqual(
            exit_conditions(98.0, 99.0, 100.0, 94.0, 95.0, 96.0),
            (True, True),
        )
        self.assertEqual(
            exit_conditions(98.0, 99.0, 97.0, 94.0, 95.0, 93.0),
            (False, False),
        )

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        values = preset["strategy"]
        config = RudaMomentumTrendConfig(
            instrument_id=InstrumentId.from_str(values["instrument_id"]),
            bar_type=BarType.from_str(values["bar_type"]),
            momentum_length=values["momentum_length"],
            trend_length=values["trend_length"],
            minimum_body_ratio=values["minimum_body_ratio"],
            order_fraction=values["order_fraction"],
            warmup_days=values["warmup_days"],
        )
        self.assertLess(int(config.momentum_length), int(config.trend_length))
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))
        self.assertGreater(int(config.warmup_days), 0)

    def test_package_exports_exactly_one_config_and_strategy(self):
        import strategies.ruda_momentum_trend as package

        self.assertEqual(
            package.__all__,
            ["RudaMomentumTrend", "RudaMomentumTrendConfig"],
        )



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import MethodType as _MethodType, SimpleNamespace as _NS  # noqa: E402
from unittest.mock import patch as _patch  # noqa: E402

import pytest as _pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide as _OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from algorover_backtest_core.discovery import resolve_strategy as _resolve_strategy  # noqa: E402
from strategies.ruda_momentum_trend import strategy as _module  # noqa: E402

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.RudaMomentumTrend
_CFG = _module.RudaMomentumTrendConfig
_SLUG = "ruda-momentum-trend"
_SIZER = "_quantity"
_LEGACY_NOTIONAL = 0.015013
_STOP_PARAMS = []
_INVALID = [{'order_fraction': 0.02}, {'max_total_exposure_fraction': 1.5}, {'leverage': 0.5}]


def _preset() -> dict:
    return _json.loads((_PACKAGE / "configs/default.json").read_text())


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    for key, value in list(cfg.items()):
        if key == "instrument_id":
            cfg[key] = _InstrumentId.from_str(value)
        elif key.endswith("bar_type"):
            cfg[key] = _BarType.from_str(value)
    return _CFG(**cfg)


_IID = _config().instrument_id
_BAR = _config().bar_type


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


def test_v3_package_discovery_resolves_strategy():
    descriptor = _resolve_strategy("ruda_momentum_trend", strategies_root=_Path(__file__).resolve().parents[2])
    assert descriptor.strategy_cls is _CLS
    assert descriptor.config_cls is _CFG


def _value(v):
    return _NS(as_double=lambda: v)


def _market_bar(high=101.0, low=99.0, close=100.0, open_=None, volume=1.0, ts_event=0, bar_type=None):
    return _NS(bar_type=bar_type or _BAR, high=_value(high), low=_value(low), close=_value(close),
               open=_value(close if open_ is None else open_), volume=_value(volume),
               ts_event=ts_event, ts_init=ts_event)


def _orders(calls):
    return [c for c in calls if c[0] in ("enter", "close", "cancel", "reduce")]


def _stub(*, long=False, short=False, pending=False, record=True, stop=None, state=None):
    calls = []
    st = {"long": long, "short": short, "pending": pending, "state": state}
    stub = _NS(
        id="S-1", instrument=object(), config=_config(), signal_bar_type=_BAR,
        portfolio=_NS(is_net_long=lambda i: st["long"], is_net_short=lambda i: st["short"]),
        cache=_NS(orders_open=lambda **kw: [1] if st["pending"] else [],
                  orders_inflight=lambda **kw: [],
                  positions_open=lambda **kw: ([_NS(avg_px_open=100.0)]
                                               if (st["long"] or st["short"]) and record else [])),
        _exit_pending=False, _stop_price=stop,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_stop_state_known", "_latch_exit", "_has_pending_orders"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    stub._process_bar_state = lambda bar, is_flat: st["state"]
    stub._enter_long = lambda price: calls.append(("enter", _OrderSide.BUY, price))
    return stub, calls, st


def test_v3_entry_opens_through_sizing_path_and_arms_source_stop():
    stub, calls, _ = _stub(state=(True, 99.0, 98.0, 95.0))
    _CLS.on_bar(stub, _market_bar(high=101.0, low=99.5, close=100.0, open_=100.0))
    assert _orders(calls) == [("enter", _OrderSide.BUY, 100.0)]
    assert stub._stop_price == _pytest.approx(99.0)


def test_v3_no_second_entry_while_long_or_pending():
    stub, calls, _ = _stub(long=True, stop=90.0, state=(True, 99.0, 98.0, 95.0))
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == []
    stub, calls, _ = _stub(pending=True, state=(True, 99.0, 98.0, 95.0))
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == []


def test_v3_source_stop_latches_reduce_only_close():
    stub, calls, _ = _stub(long=True, stop=99.0, state=(False, 99.5, 99.5, 95.0))
    _CLS.on_bar(stub, _market_bar(low=99.0, close=100.0))
    assert _orders(calls) == []
    _CLS.on_bar(stub, _market_bar(low=98.99, close=100.0))
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]
    assert stub._exit_pending is True


def test_v3_ema_exit_closes_reduce_only():
    stub, calls, _ = _stub(long=True, stop=90.0, state=(False, 101.0, 95.0, 102.0))
    _CLS.on_bar(stub, _market_bar(low=99.0, close=100.0))
    assert _orders(calls) == [("close", _IID, True)] and stub._exit_pending is False


def test_v3_restart_position_without_stop_state_is_closed():
    stub, calls, _ = _stub(long=True, stop=None, state=(False, 99.0, 98.0, 95.0))
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]
    stub, calls, _ = _stub(long=True, stop=90.0, record=False)
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]
    stub, calls, _ = _stub(short=True, stop=90.0)
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, st = _stub(pending=True, state=(True, 99.0, 98.0, 95.0))
    stub._exit_pending = True
    _CLS.on_bar(stub, _market_bar())
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    st["pending"] = False
    _CLS.on_bar(stub, _market_bar())
    assert stub._exit_pending is False and not [c for c in calls if c[0] == "enter"]
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls)[-1] == ("enter", _OrderSide.BUY, 100.0)


if __name__ == "__main__":
    unittest.main()
