import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.moving_stop_loss_tracking import (
    MovingStopLossTracking,
    MovingStopLossTrackingConfig,
)


BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


class MovingStopLossTrackingTests(unittest.TestCase):
    def test_fmz_source_defaults_construct_explicitly(self):
        config = MovingStopLossTrackingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            take_profit_ticks=400,
            period_k=13,
            period_d=3,
            smooth_k=4,
            enable_stoploss_mechanism=True,
        )
        strategy = MovingStopLossTracking(config)
        self.assertEqual(strategy.config.take_profit_ticks, 400)
        self.assertEqual(strategy.config.period_k, 13)
        self.assertEqual(strategy.config.period_d, 3)
        self.assertEqual(strategy.config.smooth_k, 4)
        self.assertTrue(strategy.config.enable_stoploss_mechanism)

    def test_signal_direction_and_thresholds_match_source(self):
        self.assertEqual(
            MovingStopLossTracking._cross_signals(30.0, 40.0, 50.0, 45.0),
            (True, False),
        )
        self.assertEqual(
            MovingStopLossTracking._cross_signals(70.0, 60.0, 50.0, 55.0),
            (False, True),
        )
        self.assertEqual(
            MovingStopLossTracking._cross_signals(70.0, 80.0, 85.0, 82.0),
            (False, False),
        )
        self.assertEqual(
            MovingStopLossTracking._cross_signals(30.0, 20.0, 15.0, 18.0),
            (False, False),
        )

    def test_pivots_confirm_after_one_right_bar(self):
        strategy = MovingStopLossTracking(
            MovingStopLossTrackingConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
            ),
        )
        first = strategy._advance_values(high=12.0, low=10.0, close=11.0)
        second = strategy._advance_values(high=15.0, low=8.0, close=12.0)
        third = strategy._advance_values(high=13.0, low=9.0, close=11.0)
        self.assertIsNone(first.pivot_low)
        self.assertIsNone(second.pivot_low)
        self.assertEqual(third.pivot_low, 8.0)
        self.assertEqual(third.pivot_high, 15.0)

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = MovingStopLossTrackingConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            **{
                key: value
                for key, value in strategy_data.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(market["instrument_id"], strategy_data["instrument_id"])
        self.assertEqual(market["bar_type"], strategy_data["bar_type"])
        self.assertFalse(payload["backtest"]["download"])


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

from strategies.moving_stop_loss_tracking import strategy as _module

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.MovingStopLossTracking
_CFG = _module.MovingStopLossTrackingConfig
_SLUG = "moving-stop-loss-tracking"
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
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(0.3)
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


# --- pivot stop exits, latch and reversal ---------------------------------------------


@_pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}])
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _CLS(_config(**overrides))


def _stub(*, long=False, short=False, record=True, pending=False, go_long=False, go_short=False):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=100.0)] if (long or short) and record else []}
    full = _config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT})
    stub = _NS(
        id="S-1", config=cfg, signal_bar_type="BT",
        instrument=_NS(price_increment=_NS(as_double=lambda: 0.01)),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False, _deferred_entry=None, _stop_long=None, _stop_short=None,
        _take_profit_price=None, _was_long=long, _was_short=short,
        _latest_pivot_low=None, _latest_pivot_high=None,
    )
    stub.signal = _module._BarSignal(go_long, go_short, None, None)
    stub._advance = lambda bar: stub.signal
    stub._enter = lambda side, price: calls.append(("enter", side))
    for name in ("on_bar", "_exit_hit", "_prepare_take_profit", "_flip", "on_position_closed",
                 "_latch_exit", "_is_flat", "_has_pending"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    return stub, calls, state


def _bar(high=101.0, low=99.0, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close))


def test_v3_flat_signal_enters_with_pivot_stop():
    stub, calls, _ = _stub(go_long=True)
    stub.on_bar(_bar(low=98.0))
    assert calls == [("enter", _Side.BUY)]
    assert stub._stop_long == 98.0 and stub._take_profit_price == _pytest.approx(104.0)


def test_v3_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _stub(short=True, go_long=True)
    stub._stop_short = 150.0
    stub.on_bar(_bar())
    assert calls == [("close", True)] and stub._deferred_entry[0] == _Side.BUY
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))
    assert ("enter", _Side.BUY) not in calls
    stub._deferred_entry = (_Side.BUY, 100.0)
    state.update(long=False, short=False, positions=[])
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))
    assert calls[-1] == ("enter", _Side.BUY)


def test_v3_pivot_stop_latches_reduce_only_close_until_flat():
    stub, calls, state = _stub(long=True)
    stub._stop_long = 95.0
    stub.on_bar(_bar(low=95.01))
    assert calls == []
    stub.on_bar(_bar(low=95.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, positions=[], pending=True)
    stub.signal = _module._BarSignal(True, False, None, None)
    stub.on_bar(_bar())
    assert stub._exit_pending and ("enter", _Side.BUY) not in calls
    state["pending"] = False
    stub.on_bar(_bar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_v3_short_take_profit_closes():
    stub, calls, _ = _stub(short=True)
    stub._stop_short = 110.0
    stub._take_profit_price = 96.0
    stub.on_bar(_bar(low=96.0))
    assert calls == [("cancel",), ("close", True)]


def test_v3_restart_without_recorded_stop_is_closed():
    stub, calls, _ = _stub(long=True)
    stub.on_bar(_bar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_v3_position_without_strategy_record_is_closed():
    stub, calls, _ = _stub(short=True, record=False)
    stub._stop_short = 150.0
    stub.on_bar(_bar())
    assert calls == [("cancel",), ("close", True)]


def test_v3_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True, go_long=True)
    stub.on_bar(_bar())
    assert calls == []
