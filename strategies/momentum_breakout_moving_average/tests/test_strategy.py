import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.momentum_breakout_moving_average import MomentumBreakoutMovingAverage
from strategies.momentum_breakout_moving_average import MomentumBreakoutMovingAverageConfig
from strategies.momentum_breakout_moving_average.strategy import bracket_exit
from strategies.momentum_breakout_moving_average.strategy import entry_signals


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = MomentumBreakoutMovingAverageConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_length=12,
            slow_length=26,
            base_length=100,
            macd_signal_length=9,
            macd_fast_length=12,
            macd_slow_length=26,
            pump_pct=6.0,
            stop_loss_pct=2.0,
            take_profit_pct=6.0,
        )
        strategy = MomentumBreakoutMovingAverage(config)
        self.assertEqual(strategy.config.fast_length, 12)
        self.assertEqual(strategy.config.macd_signal_length, 9)
        self.assertEqual(strategy.config.take_profit_pct, 6.0)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        config = MomentumBreakoutMovingAverageConfig(**payload["strategy"])
        strategy = MomentumBreakoutMovingAverage(config)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_length, config.slow_length)
        self.assertLess(config.macd_fast_length, config.macd_slow_length)
        self.assertGreater(config.stop_loss_pct, 0.0)
        self.assertGreater(config.take_profit_pct, 0.0)
        self.assertIsInstance(strategy, MomentumBreakoutMovingAverage)

    def test_each_entry_branch_preserves_source_direction(self) -> None:
        ma = entry_signals(
            previous_fast=99.0,
            previous_slow=100.0,
            fast=101.0,
            slow=100.0,
            previous_delta=-1.0,
            delta=-0.5,
            open_price=100.0,
            close_price=101.0,
            pump_pct=6.0,
        )
        macd = entry_signals(
            previous_fast=99.0,
            previous_slow=100.0,
            fast=99.5,
            slow=100.0,
            previous_delta=-0.1,
            delta=0.1,
            open_price=100.0,
            close_price=101.0,
            pump_pct=6.0,
        )
        pump = entry_signals(
            previous_fast=None,
            previous_slow=None,
            fast=None,
            slow=None,
            previous_delta=None,
            delta=None,
            open_price=100.0,
            close_price=106.01,
            pump_pct=6.0,
        )
        self.assertEqual(ma, {"ma_cross": True, "macd_cross": False, "pump": False})
        self.assertEqual(macd, {"ma_cross": False, "macd_cross": True, "pump": False})
        self.assertEqual(pump, {"ma_cross": False, "macd_cross": False, "pump": True})

    def test_bracket_exit_uses_fixed_entry_price_levels(self) -> None:
        stop = bracket_exit(
            open_price=100.0,
            high_price=101.0,
            low_price=97.9,
            entry_price=100.0,
            stop_loss_pct=2.0,
            take_profit_pct=6.0,
        )
        take = bracket_exit(
            open_price=100.0,
            high_price=106.1,
            low_price=99.0,
            entry_price=100.0,
            stop_loss_pct=2.0,
            take_profit_pct=6.0,
        )
        self.assertEqual(stop, "stop")
        self.assertEqual(take, "take_profit")


if __name__ == "__main__":
    unittest.main()


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import MethodType as _MethodType, SimpleNamespace as _NS  # noqa: E402
from unittest.mock import patch as _patch  # noqa: E402

import pytest as _pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide as _Side  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from strategies.momentum_breakout_moving_average import strategy as _module  # noqa: E402

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.MomentumBreakoutMovingAverage
_CFG = _module.MomentumBreakoutMovingAverageConfig
_SLUG = "momentum-breakout-moving-average"
_SIZER = "_quantity"
_LEGACY_NOTIONAL = 0.1
_STOP_PARAMS = ("stop_loss_pct",)
_INVALID = [{"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}, {"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}]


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
    # Scale the budget so the rounded quantity is well above the 0.01 step.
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


def _market_bar(high, low, close, open_=None, volume=1.0):
    return _NS(bar_type=_BarType.from_str(_preset()["strategy"]["bar_type"]), high=_value(high),
               low=_value(low), close=_value(close), open=_value(close if open_ is None else open_),
               volume=_value(volume), ts_event=0)


def _orders(calls):
    return [c for c in calls if c[0] != "signal"]


_STOP_PCT = _preset()["strategy"]["stop_loss_pct"]
_TP_PCT = _preset()["strategy"]["take_profit_pct"]
_BOUND = ("_risk_exit", "_bracket_hit", "_latch_exit", "_is_in_position", "on_position_closed")


def _stub(*, long=False, pending=False, avg_px_open=100.0, open_positions=None, entry=False,
          entry_price=0.0):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if long else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "pending": pending, "entry": entry}
    bar_type = _market_bar(1, 1, 1).bar_type
    stub = _NS(
        id="S-1", instrument=object(), signal_bar_type=bar_type, _entry_price=entry_price,
        config=_NS(**{**_preset()["strategy"], "instrument_id": _INSTRUMENT, "bar_type": bar_type}),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: False),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False,
        _has_pending=lambda: state["pending"],
        _advance=lambda bar, trade: {"ma_cross": state["entry"], "macd_cross": False, "pump": False},
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda price: calls.append(("enter", price)),
    )
    for name in _BOUND:
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    return stub, calls, state


def test_v3_entry_only_from_flat_and_never_adds():
    stub, calls, _ = _stub(entry=True)
    _CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert _orders(calls) == [("enter", 100.0)]
    stub, calls, _ = _stub(long=True, entry=True, entry_price=100.0)
    _CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []
    stub, calls, _ = _stub(pending=True, entry=True)
    _CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def test_v3_source_stop_and_take_profit_close_reduce_only_and_latch():
    stop = 100.0 * (1.0 - _STOP_PCT / 100.0)
    stub, calls, _ = _stub(long=True, entry_price=100.0)
    _CLS.on_bar(stub, _market_bar(101.0, stop + 0.01, 100.0, open_=100.0))
    assert calls == []
    _CLS.on_bar(stub, _market_bar(101.0, stop, 100.0, open_=100.0))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True
    take = 100.0 * (1.0 + _TP_PCT / 100.0)
    stub, calls, _ = _stub(long=True, entry_price=100.0, entry=True)
    _CLS.on_bar(stub, _market_bar(take, 99.5, take, open_=100.0))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]


def test_v3_restart_stop_rebuilt_from_average_entry_or_closed():
    stub, calls, _ = _stub(long=True, avg_px_open=200.0)
    _CLS.on_bar(stub, _market_bar(201.0, 200.0 * (1.0 - _STOP_PCT / 100.0), 199.0, open_=200.0))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    stub2, calls2, _ = _stub(long=True, open_positions=[])
    _CLS.on_bar(stub2, _market_bar(101.0, 99.9, 100.0, open_=100.0))
    assert calls2 == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub2._exit_pending is True


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(pending=True, entry=True)
    stub._exit_pending = True
    _CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False
    assert calls[-1] == ("enter", 100.0)
