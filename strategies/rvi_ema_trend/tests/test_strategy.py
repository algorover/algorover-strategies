import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.rvi_ema_trend import RviEmaTrend, RviEmaTrendConfig
from strategies.rvi_ema_trend.strategy import _RviCalculator


class RviEmaTrendTests(unittest.TestCase):
    def setUp(self) -> None:
        self.instrument_id = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")

    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = RviEmaTrendConfig(
            instrument_id=self.instrument_id,
            bar_type=self.bar_type,
            rvi_period=4,
            atr_period=19,
            fast_ema_period=95,
            slow_ema_period=200,
            atr_sl_multiplier=2.0,
            atr_tp_multiplier=1.0,
        )
        self.assertEqual(config.rvi_period, 4)
        self.assertEqual(config.atr_period, 19)
        self.assertEqual(config.fast_ema_period, 95)
        self.assertEqual(config.slow_ema_period, 200)
        self.assertEqual(config.atr_sl_multiplier, 2.0)
        self.assertEqual(config.atr_tp_multiplier, 1.0)

    def test_rvi_calculator_emits_both_crossover_directions(self) -> None:
        calculator = _RviCalculator(period=2)
        results = []
        bodies = [-1.0, -0.8, -0.4, 0.2, 0.8, 1.0, 0.4, -0.2, -0.8, -1.0, -0.4, 0.4, 1.0]
        for body in bodies:
            close = 10.0
            result = calculator.update(close - body, 12.0, 8.0, close)
            if result is not None:
                results.append(result[2:])
        self.assertIn((True, False), results)
        self.assertIn((False, True), results)

    def test_entry_direction_preserves_strict_price_and_ema_filters(self) -> None:
        self.assertEqual(
            RviEmaTrend._entry_direction(
                cross_above=True,
                cross_below=False,
                low=101.0,
                high=103.0,
                fast_ema=100.0,
                slow_ema=99.0,
            ),
            1,
        )
        self.assertEqual(
            RviEmaTrend._entry_direction(
                cross_above=False,
                cross_below=True,
                low=97.0,
                high=99.0,
                fast_ema=100.0,
                slow_ema=101.0,
            ),
            -1,
        )
        self.assertEqual(
            RviEmaTrend._entry_direction(
                cross_above=True,
                cross_below=False,
                low=100.0,
                high=102.0,
                fast_ema=100.0,
                slow_ema=99.0,
            ),
            0,
        )

    def test_risk_levels_use_entry_bar_extremes_and_atr(self) -> None:
        self.assertEqual(RviEmaTrend._risk_levels(1, 95.0, 105.0, 3.0, 2.0, 1.0), (89.0, 108.0))
        self.assertEqual(RviEmaTrend._risk_levels(-1, 95.0, 105.0, 3.0, 2.0, 1.0), (111.0, 92.0))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = dict(payload["strategy"])
        instrument_id = InstrumentId.from_str(strategy_data.pop("instrument_id"))
        bar_type = BarType.from_str(strategy_data.pop("bar_type"))
        config = RviEmaTrendConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            **strategy_data,
        )
        self.assertEqual(config.instrument_id, instrument_id)
        self.assertEqual(config.bar_type.instrument_id, instrument_id)
        self.assertGreater(config.warmup_days, 0)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(market["instrument_id"], str(instrument_id))
        self.assertEqual(market["bar_type"], str(bar_type))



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
from strategies.rvi_ema_trend import strategy as _module  # noqa: E402

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.RviEmaTrend
_CFG = _module.RviEmaTrendConfig
_SLUG = "rvi-ema-trend"
_SIZER = "_quantity"
_LEGACY_NOTIONAL = 1.0
_STOP_PARAMS = ['atr_sl_multiplier']
_INVALID = [{'order_fraction': 1.0, 'max_total_exposure_fraction': 0.5}, {'max_total_exposure_fraction': 1.5}, {'leverage': 0.5}, {'atr_sl_multiplier': 0.05}]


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
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(0.95)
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
    descriptor = _resolve_strategy("rvi_ema_trend", strategies_root=_Path(__file__).resolve().parents[2])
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


_SIG_NONE = {"cross_above": False, "cross_below": False, "fast_ema": 90.0, "slow_ema": 80.0, "atr": 2.0}
_SIG_LONG = {"cross_above": True, "cross_below": False, "fast_ema": 90.0, "slow_ema": 80.0, "atr": 2.0}


def _stub(*, side=0, pending=False, record=True, stop=None, target=None, signal=_SIG_NONE):
    calls = []
    st = {"side": side, "pending": pending, "signal": signal}
    stub = _NS(
        id="S-1", instrument=object(), config=_config(),
        portfolio=_NS(is_net_long=lambda i: st["side"] == 1, is_net_short=lambda i: st["side"] == -1),
        cache=_NS(orders_open=lambda **kw: [1] if st["pending"] else [],
                  orders_inflight=lambda **kw: [],
                  positions_open=lambda **kw: ([_NS(avg_px_open=100.0)] if st["side"] and record else [])),
        _exit_pending=False, _stop_price=stop, _target_price=target,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _entry_direction=_CLS._entry_direction, _risk_levels=_CLS._risk_levels,
    )
    for name in ("_levels_known", "_latch_exit", "_has_pending_orders"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    stub._advance_indicators = lambda bar: st["signal"]

    def _enter(side, price):
        calls.append(("enter", side, price))
        return True

    stub._enter = _enter
    return stub, calls, st


def test_v3_flat_signal_opens_through_sizing_path_and_arms_levels():
    stub, calls, _ = _stub(signal=_SIG_LONG)
    _CLS.on_bar(stub, _market_bar(high=101.0, low=95.0, close=100.0))
    assert _orders(calls) == [("enter", _OrderSide.BUY, 100.0)]
    assert (stub._stop_price, stub._target_price) == (91.0, 103.0)


def test_v3_no_second_entry_while_in_position_or_pending():
    stub, calls, _ = _stub(side=1, stop=90.0, target=110.0, signal=_SIG_LONG)
    _CLS.on_bar(stub, _market_bar(high=101.0, low=95.0))
    assert _orders(calls) == []
    stub, calls, _ = _stub(pending=True, signal=_SIG_LONG)
    _CLS.on_bar(stub, _market_bar(high=101.0, low=95.0))
    assert _orders(calls) == []


def test_v3_atr_stop_runs_before_pending_check_and_latches():
    stub, calls, _ = _stub(side=1, pending=True, stop=95.0, target=110.0, signal=None)
    _CLS.on_bar(stub, _market_bar(low=95.0))
    assert _orders(calls) == []
    _CLS.on_bar(stub, _market_bar(low=94.99))
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]
    assert stub._exit_pending is True
    stub, calls, _ = _stub(side=-1, stop=105.0, target=90.0)
    _CLS.on_bar(stub, _market_bar(high=105.01))
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]


def test_v3_target_closes_reduce_only():
    stub, calls, _ = _stub(side=1, stop=90.0, target=101.0)
    _CLS.on_bar(stub, _market_bar(high=101.01, low=99.0))
    assert _orders(calls) == [("close", _IID, True)] and stub._exit_pending is False


def test_v3_restart_position_without_levels_is_closed():
    stub, calls, _ = _stub(side=1)
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]
    stub, calls, _ = _stub(side=-1, stop=110.0, target=90.0, record=False)
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, st = _stub(pending=True, signal=_SIG_LONG)
    stub._exit_pending = True
    _CLS.on_bar(stub, _market_bar(high=101.0, low=95.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    st["pending"] = False
    _CLS.on_bar(stub, _market_bar(high=101.0, low=95.0))
    assert stub._exit_pending is False and not [c for c in calls if c[0] == "enter"]
    _CLS.on_bar(stub, _market_bar(high=101.0, low=95.0))
    assert _orders(calls)[-1] == ("enter", _OrderSide.BUY, 100.0)


if __name__ == "__main__":
    unittest.main()
