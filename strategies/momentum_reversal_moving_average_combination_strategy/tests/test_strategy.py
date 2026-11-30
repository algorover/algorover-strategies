from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.momentum_reversal_moving_average_combination_strategy.strategy import ExitReason
from strategies.momentum_reversal_moving_average_combination_strategy.strategy import (
    MomentumReversalMovingAverageCombinationConfig,
)
from strategies.momentum_reversal_moving_average_combination_strategy.strategy import SignalDirection
from strategies.momentum_reversal_moving_average_combination_strategy.strategy import (
    advance_ribbon_count,
)
from strategies.momentum_reversal_moving_average_combination_strategy.strategy import (
    ribbon_entry_direction,
)
from strategies.momentum_reversal_moving_average_combination_strategy.strategy import (
    source_exit_reason,
)


class MomentumReversalMovingAverageCombinationTest(unittest.TestCase):
    def test_source_defaults_construct_config(self) -> None:
        config = MomentumReversalMovingAverageCombinationConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL"),
            fast_lower_period=5,
            fast_upper_period=25,
            slow_lower_period=28,
            slow_upper_period=72,
            warmup_days=1,
            use_renko_body=True,
            trailing_stop_enabled=True,
            trailing_stop_pct=3.0,
            take_profit_enabled=True,
            take_profit_pct=3.0,
            trailing_profit_pct=1.0,
            stop_loss_enabled=False,
            stop_loss_pct=3.0,
        )

        self.assertEqual(config.fast_lower_period, 5)
        self.assertEqual(config.fast_upper_period, 25)
        self.assertEqual(config.slow_lower_period, 28)
        self.assertEqual(config.slow_upper_period, 72)
        self.assertTrue(config.use_renko_body)
        self.assertFalse(config.stop_loss_enabled)

    def test_ribbon_count_requires_alignment_and_expansion(self) -> None:
        self.assertEqual(advance_ribbon_count(1.0, None, 4, True), 0)
        self.assertEqual(advance_ribbon_count(2.0, 1.0, 1, True), 2)
        self.assertEqual(advance_ribbon_count(1.0, 2.0, 2, True), 0)
        self.assertEqual(advance_ribbon_count(-2.0, -1.0, 1, False), 2)
        self.assertEqual(advance_ribbon_count(-1.0, -2.0, 2, False), 0)

    def test_combined_signal_fires_only_on_activation_edge(self) -> None:
        direction, long_active, short_active = ribbon_entry_direction(
            2, 0, 3, 0, 4, 0, False, False
        )
        self.assertIs(direction, SignalDirection.LONG)
        self.assertTrue(long_active)
        self.assertFalse(short_active)

        direction, _, _ = ribbon_entry_direction(3, 0, 4, 0, 5, 0, True, False)
        self.assertIsNone(direction)

        direction, long_active, short_active = ribbon_entry_direction(
            0, 2, 0, 3, 0, 4, False, False
        )
        self.assertIs(direction, SignalDirection.SHORT)
        self.assertFalse(long_active)
        self.assertTrue(short_active)

    def test_long_exit_preserves_trailing_stop_and_activated_profit(self) -> None:
        common = {
            "direction": SignalDirection.LONG,
            "entry_price": 100.0,
            "body_high": 103.5,
            "trailing_stop_enabled": True,
            "trailing_stop_pct": 3.0,
            "take_profit_enabled": True,
            "take_profit_pct": 3.0,
            "trailing_profit_pct": 1.0,
            "stop_loss_enabled": False,
            "stop_loss_pct": 3.0,
        }
        self.assertIsNone(
            source_exit_reason(high_water=102.0, low_water=99.0, body_low=100.0, **common)
        )
        self.assertIs(
            source_exit_reason(high_water=104.0, low_water=99.0, body_low=102.9, **common),
            ExitReason.TAKE_PROFIT,
        )
        self.assertIs(
            source_exit_reason(high_water=102.0, low_water=98.0, body_low=98.9, **common),
            ExitReason.TRAILING_STOP,
        )

    def test_short_exit_preserves_trailing_stop_and_activated_profit(self) -> None:
        common = {
            "direction": SignalDirection.SHORT,
            "entry_price": 100.0,
            "body_low": 96.5,
            "trailing_stop_enabled": True,
            "trailing_stop_pct": 3.0,
            "take_profit_enabled": True,
            "take_profit_pct": 3.0,
            "trailing_profit_pct": 1.0,
            "stop_loss_enabled": False,
            "stop_loss_pct": 3.0,
        }
        self.assertIsNone(
            source_exit_reason(high_water=101.0, low_water=98.0, body_high=100.0, **common)
        )
        self.assertIs(
            source_exit_reason(high_water=101.0, low_water=96.0, body_high=97.0, **common),
            ExitReason.TAKE_PROFIT,
        )
        self.assertIs(
            source_exit_reason(high_water=102.0, low_water=98.0, body_high=101.0, **common),
            ExitReason.TRAILING_STOP,
        )

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        markets = payload["backtest"]["markets"]
        config = MomentumReversalMovingAverageCombinationConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            fast_lower_period=strategy["fast_lower_period"],
            fast_upper_period=strategy["fast_upper_period"],
            slow_lower_period=strategy["slow_lower_period"],
            slow_upper_period=strategy["slow_upper_period"],
            warmup_days=strategy["warmup_days"],
            use_renko_body=strategy["use_renko_body"],
            trailing_stop_enabled=strategy["trailing_stop_enabled"],
            trailing_stop_pct=strategy["trailing_stop_pct"],
            take_profit_enabled=strategy["take_profit_enabled"],
            take_profit_pct=strategy["take_profit_pct"],
            trailing_profit_pct=strategy["trailing_profit_pct"],
            stop_loss_enabled=strategy["stop_loss_enabled"],
            stop_loss_pct=strategy["stop_loss_pct"],
            hard_stop_loss_pct=strategy["hard_stop_loss_pct"],
            initial_capital=strategy["initial_capital"],
            leverage=strategy["leverage"],
            order_fraction=strategy["order_fraction"],
            max_equivalent_leverage=strategy["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy["max_total_exposure_fraction"],
        )

        self.assertEqual(len(markets), 1)
        self.assertEqual(markets[0]["instrument_id"], strategy["instrument_id"])
        self.assertEqual(markets[0]["bar_type"], strategy["bar_type"])
        self.assertGreater(config.warmup_days * 24 * 60, config.slow_upper_period * 3)
        self.assertLessEqual(config.trailing_profit_pct, config.take_profit_pct)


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

from strategies.momentum_reversal_moving_average_combination_strategy import strategy as _module

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.MomentumReversalMovingAverageCombination
_CFG = _module.MomentumReversalMovingAverageCombinationConfig
_SLUG = "momentum-reversal-moving-average-combination-strategy"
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
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(0.00061133)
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
_DIR = _module.SignalDirection


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, direction=_DIR.LONG,
          trade=None, **cfg):
    calls = []
    state = {"long": long, "short": short, "pending": pending, "direction": direction,
             "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _config(**cfg)
    fields = {k: getattr(full, k) for k in full.__struct_fields__}
    fields.update(instrument_id=_INSTRUMENT, bar_type="BT")
    stub = _NS(
        id="S-1", config=_NS(**fields), instrument=object(),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only=False: calls.append(("close", reduce_only)),
        order_factory=_NS(market=lambda **kw: kw),
        submit_order=lambda order: calls.append(("enter", order["order_side"])),
        _qty=lambda price: 1.0, _exit_pending=False,
        _trade_direction=trade, _high_water=100.5 if trade else None, _low_water=99.5 if trade else None,
        _update_ribbons=lambda close: state["direction"], _indicators_initialized=lambda: True,
    )
    for name in ("_has_pending_orders", "_latch_exit", "_hard_stop_hit", "_open_trade", "_clear_trade",
                 "_close_trade", "_source_bar_extremes", "on_bar"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    return stub, calls, state


def test_v3_entries_only_from_flat_without_pending():
    stub, calls, _ = _stub()
    stub.on_bar(_vbar())
    assert calls == [("enter", _Side.BUY)] and stub._trade_direction is _DIR.LONG
    stub, calls, _ = _stub(direction=_DIR.SHORT)
    stub.on_bar(_vbar())
    assert calls == [("enter", _Side.SELL)]
    stub, calls, _ = _stub(pending=True)
    stub.on_bar(_vbar())
    assert calls == [] and stub._trade_direction is None


def test_v3_rejected_sizing_leaves_no_trade_state():
    stub, calls, _ = _stub()
    stub._qty = lambda price: None
    stub.on_bar(_vbar())
    assert calls == [] and stub._trade_direction is None


def test_v3_active_trade_never_adds():
    stub, calls, _ = _stub(long=True, trade=_DIR.LONG, direction=_DIR.LONG)
    stub.on_bar(_vbar(high=100.2, low=99.9, close=100.1, open_=100.0))
    assert calls == []


def test_v3_hard_stop_from_actual_fill_latches_until_flat():
    stub, calls, state = _stub(long=True, trade=_DIR.LONG, direction=None,
                               trailing_stop_enabled=False, take_profit_enabled=False)
    stub.on_bar(_vbar(high=100.0, low=100.0 - _PCT + 0.01, close=100.0, open_=100.0))
    assert calls == []
    stub.on_bar(_vbar(high=100.0, low=100.0 - _PCT, close=100.0, open_=100.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    assert stub._trade_direction is None
    state.update(long=False, positions=[], pending=True, direction=_DIR.LONG)
    stub.on_bar(_vbar())
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    stub.on_bar(_vbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_v3_short_hard_stop_and_source_trailing_stop():
    stub, calls, _ = _stub(short=True, trade=_DIR.SHORT, direction=None,
                           trailing_stop_enabled=False, take_profit_enabled=False)
    stub.on_bar(_vbar(high=100.0 + _PCT, low=100.0, close=100.0, open_=100.0))
    assert calls == [("cancel",), ("close", True)]
    stub, calls, _ = _stub(long=True, trade=_DIR.LONG, direction=None)
    stub.on_bar(_vbar(high=100.0, low=97.0, close=97.4, open_=100.0))
    assert calls == [("cancel",), ("close", True)]


def test_v3_restart_position_rebuilds_stop_from_avg_px_open_or_is_closed():
    stub, calls, _ = _stub(long=True, avg=200.0, trade=_DIR.LONG, direction=None,
                           trailing_stop_enabled=False, take_profit_enabled=False)
    stub.on_bar(_vbar(high=200.0, low=200.0 * (1 - _PCT / 100.0), close=199.0, open_=199.5))
    assert calls == [("cancel",), ("close", True)]
    stub, calls, _ = _stub(long=True, trade=None, direction=_DIR.LONG)
    stub.on_bar(_vbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    stub, calls, _ = _stub(long=True, record=False, trade=_DIR.LONG, direction=None)
    stub.on_bar(_vbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


@_pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"hard_stop_loss_pct": 0.05},
    {"hard_stop_loss_pct": 150.0},
    {"stop_loss_pct": 0.05},
])
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _CLS(_config(**overrides))
