from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import moving_average_trend_v02 as strategy_package
from strategies.moving_average_trend_v02.strategy import MovingAverageTrendV02Config
from strategies.moving_average_trend_v02.strategy import _CrossDuration
from strategies.moving_average_trend_v02.strategy import fmz_signal


class SignalRulesTest(unittest.TestCase):
    def test_cross_duration_counts_only_the_current_side(self) -> None:
        duration = _CrossDuration()
        self.assertEqual(duration.update(1.0, 2.0), -1)
        self.assertEqual(duration.update(1.0, 2.0), -2)
        self.assertEqual(duration.update(3.0, 2.0), 1)
        self.assertEqual(duration.update(3.0, 2.0), 2)
        self.assertEqual(duration.update(2.0, 2.0), 0)

    def test_bearish_duration_rebound_enters_long(self) -> None:
        action, trough, peak = fmz_signal("FLAT", -3, 0, 0, 1, 2, 100.0, None, 4.0)
        self.assertIsNone(action)
        self.assertEqual((trough, peak), (-3, 0))
        action, trough, peak = fmz_signal("FLAT", -2, trough, peak, 1, 2, 101.0, None, 4.0)
        self.assertEqual(action, "ENTER_LONG")
        self.assertEqual((trough, peak), (-3, 0))

    def test_bullish_pullback_exits_only_above_profit_distance(self) -> None:
        action, trough, peak = fmz_signal("LONG", 4, 0, 0, 1, 2, 105.0, 100.0, 4.0)
        self.assertIsNone(action)
        self.assertEqual(peak, 4)
        action, trough, peak = fmz_signal("LONG", 2, trough, peak, 1, 2, 104.0, 100.0, 4.0)
        self.assertIsNone(action)
        action, trough, peak = fmz_signal("LONG", 2, trough, peak, 1, 2, 104.01, 100.0, 4.0)
        self.assertEqual(action, "EXIT_LONG")
        self.assertEqual(peak, 4)


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = MovingAverageTrendV02Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            fast_period=2,
            slow_period=4,
            enter_period=1,
            exit_fast_period=2,
            exit_slow_period=4,
            exit_period=2,
            order_fraction=0.5,
            ma_type=0,
            profit_distance=4.0,
            warmup_days=1,
        )
        self.assertEqual((config.fast_period, config.slow_period), (2, 4))
        self.assertEqual((config.enter_period, config.exit_period), (1, 2))
        self.assertEqual((config.order_fraction, config.ma_type), (0.5, 0))

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = MovingAverageTrendV02Config(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_period, config.slow_period)
        self.assertLess(config.exit_fast_period, config.exit_slow_period)
        self.assertLessEqual(config.order_fraction, config.max_total_exposure_fraction)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "moving_average_trend_v02", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(descriptor.strategy_cls.__name__, "MovingAverageTrendV02")
        self.assertEqual(descriptor.config_cls.__name__, "MovingAverageTrendV02Config")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["MovingAverageTrendV02", "MovingAverageTrendV02Config"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "moving-average-trend-v02")
        self.assertTrue(payload["version"])


if __name__ == "__main__":
    unittest.main()


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest as _pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide as _Side
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.moving_average_trend_v02 import strategy as _module

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.MovingAverageTrendV02
_CFG = _module.MovingAverageTrendV02Config
_SLUG = "moving-average-trend-v02"
_INSTRUMENT = "ETHUSDT-PERP.BINANCE"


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
    snapshot = _NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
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
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0, max_total_exposure_fraction=1.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0, max_total_exposure_fraction=1.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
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
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(0.5)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _price(value):
    return _NS(as_double=lambda: value)


def _market_bar(high, low, close, open_=None):
    return _NS(high=_price(high), low=_price(low), close=_price(close),
               open=_price(close if open_ is None else open_))


# --- loss exit, latch and restart -----------------------------------------------------


@_pytest.mark.parametrize("overrides", [{'order_fraction': 0.7}, {'max_total_exposure_fraction': 1.5}, {'stop_loss_pct': 0.05}, {'stop_loss_pct': 100.0}])
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _CLS(_config(**overrides))


def _gate_stub(*, long=False, short=False, avg=100.0, record=True, pending=False):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT})
    stub = _NS(
        id="S-1", config=cfg, instrument=object(), _exit_pending=False,
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
    )
    for name in ("_risk_gate", "_risk_exit_hit", "_latch_exit", "_has_pending_orders"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    return stub, calls, state


def _gbar(high=101.0, low=99.0, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close),
               volume=f(1.0), ts_event=0)


def test_v3_flat_account_is_not_gated():
    stub, calls, _ = _gate_stub()
    assert stub._risk_gate(_gbar()) is False and calls == []


def test_v3_stop_loss_from_actual_fill_latches_reduce_only_close():
    stub, calls, state = _gate_stub(long=True, avg=100.0)
    assert stub._risk_gate(_gbar(low=95.01)) is False and calls == []
    assert stub._risk_gate(_gbar(low=95.0)) is True
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat = dict(long=False, short=False, positions=[])
    state.update(_flat, pending=True)
    assert stub._risk_gate(_gbar()) is True and stub._exit_pending
    assert ("close", True) in calls
    state["pending"] = False
    assert stub._risk_gate(_gbar()) is False and not stub._exit_pending


def test_v3_restart_position_without_record_is_closed():
    stub, calls, _ = _gate_stub(long=True, record=False)
    assert stub._risk_gate(_gbar()) is True
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_v3_restart_position_with_record_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _gate_stub(long=True, avg=200.0)
    assert stub._risk_gate(_gbar(low=190.5, high=201.0, close=199.0)) is False
    assert calls == []
    assert stub._risk_gate(_gbar(low=190.0, high=201.0, close=199.0)) is True
    assert calls == [("cancel",), ("close", True)]


def test_v3_on_bar_blocks_signal_processing_while_exit_latched():
    seen = []
    stub = _NS(config=_NS(bar_type="BT"), instrument=object(),
               _process_bar=lambda bar, trade: seen.append(trade))
    stub._risk_gate = lambda bar: True
    _CLS.on_bar(stub, _gbar())
    stub._risk_gate = lambda bar: False
    _CLS.on_bar(stub, _gbar())
    assert seen == [False, True]
