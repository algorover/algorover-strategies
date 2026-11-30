import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.moving_average_rebound_strategy import (
    MovingAverageReboundStrategy,
    MovingAverageReboundStrategyConfig,
)


BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(high: float, low: float, ts: int) -> Bar:
    midpoint = (high + low) / 2.0
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{midpoint:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{midpoint:.2f}"),
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


def _source_config(**overrides) -> MovingAverageReboundStrategyConfig:
    values = {
        "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
        "bar_type": BAR_TYPE,
    }
    values.update(overrides)
    return MovingAverageReboundStrategyConfig(**values)


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = _source_config(
            lips_length=5,
            teeth_length=8,
            jaw_length=13,
            lips_offset=3,
            teeth_offset=5,
            jaw_offset=8,
            fractal_period=2,
            show_support_resistance=True,
            support_resistance_length=13,
        )
        strategy = MovingAverageReboundStrategy(config)
        self.assertEqual(strategy.config.lips_length, 5)
        self.assertEqual(strategy.config.jaw_length, 13)
        self.assertEqual(strategy.config.support_resistance_length, 13)

    def test_new_or_equal_rolling_low_signals_support(self):
        strategy = MovingAverageReboundStrategy(_source_config(support_resistance_length=3))
        signals = [
            strategy._advance(_bar(12.0, 10.0, 1)),
            strategy._advance(_bar(13.0, 11.0, 2)),
            strategy._advance(_bar(14.0, 10.0, 3)),
            strategy._advance(_bar(15.0, 12.0, 4)),
        ]
        self.assertEqual([signal[0] for signal in signals], [True, False, True, False])

    def test_new_or_equal_rolling_high_signals_resistance(self):
        strategy = MovingAverageReboundStrategy(_source_config(support_resistance_length=3))
        signals = [
            strategy._advance(_bar(12.0, 10.0, 1)),
            strategy._advance(_bar(11.0, 9.0, 2)),
            strategy._advance(_bar(12.0, 8.0, 3)),
            strategy._advance(_bar(10.0, 7.0, 4)),
        ]
        self.assertEqual([signal[1] for signal in signals], [True, False, True, False])

    def test_source_stop_condition_is_unreachable_for_positive_prices(self):
        for close in (0.01, 1.0, 100000.0):
            self.assertFalse(close <= close * 0.95)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = MovingAverageReboundStrategyConfig(
            instrument_id=InstrumentId.from_str(values["instrument_id"]),
            bar_type=BarType.from_str(values["bar_type"]),
            lips_length=values["lips_length"],
            teeth_length=values["teeth_length"],
            jaw_length=values["jaw_length"],
            lips_offset=values["lips_offset"],
            teeth_offset=values["teeth_offset"],
            jaw_offset=values["jaw_offset"],
            fractal_period=values["fractal_period"],
            show_support_resistance=values["show_support_resistance"],
            support_resistance_length=values["support_resistance_length"],
            order_fraction=values["order_fraction"],
            warmup_days=values["warmup_days"],
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, 200)
        self.assertGreaterEqual(config.support_resistance_length, 1)

    def test_marketplace_manifest_keeps_assigned_identity(self):
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "moving-average-rebound-strategy")
        self.assertTrue(payload["version"])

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

from strategies.moving_average_rebound_strategy import strategy as _module  # noqa: E402

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.MovingAverageReboundStrategy
_CFG = _module.MovingAverageReboundStrategyConfig
_SLUG = "moving-average-rebound-strategy"
_SIZER = "_quantity"
_LEGACY_NOTIONAL = 0.00061133
_STOP_PARAMS = ("stop_loss_pct",)
_INVALID = [{"order_fraction": 0.001}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"stop_loss_pct": 0.05}]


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
_BOUND = ("_stop_hit", "_latch_exit", "_risk_exit", "_is_in_position", "_enter_long")


def _stub(*, long=False, pending=False, signal=(False, False), avg_px_open=100.0,
          open_positions=None, legs=0):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if long else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "pending": pending, "signal": signal}
    stub = _NS(
        id="S-1", instrument=object(), signal_bar_type=_market_bar(1, 1, 1).bar_type,
        MAX_ENTRIES=_CLS.MAX_ENTRIES, _submitted_entries=legs,
        config=_NS(**{**_preset()["strategy"], "instrument_id": _INSTRUMENT}),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: False),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)) or True,
    )
    for name in _BOUND:
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    stub._update_signal = lambda bar: state["signal"]
    return stub, calls, state


_SUPPORT = (True, False)
_RESISTANCE = (False, True)


def test_v3_support_adds_legs_until_source_bound_then_stops():
    stub, calls, _ = _stub(long=True, signal=_SUPPORT, legs=_CLS.MAX_ENTRIES - 1)
    _CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert _orders(calls) == [("enter", _Side.BUY, 100.0)]
    assert stub._submitted_entries == _CLS.MAX_ENTRIES
    _CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert _orders(calls) == [("enter", _Side.BUY, 100.0)]


def test_v3_pending_order_blocks_next_leg():
    stub, calls, _ = _stub(long=True, pending=True, signal=_SUPPORT, legs=1)
    _CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert _orders(calls) == []


def test_v3_rejected_leg_does_not_count():
    stub, calls, _ = _stub(signal=_SUPPORT)
    stub._enter = lambda side, price: False
    _CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._submitted_entries == 0


def test_v3_last_allowed_leg_is_sized_and_envelope_rejects_beyond():
    stub = _sizing_stub()
    cfg = stub.config
    leg = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    assert _size(stub, gross=leg * (_CLS.MAX_ENTRIES - 1)) is not None
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    assert _size(stub, gross=cap - leg / 2) is None
    assert cfg.order_fraction * _CLS.MAX_ENTRIES <= cfg.max_total_exposure_fraction


def test_v3_resistance_closes_accumulated_long_reduce_only_and_resets_legs():
    stub, calls, _ = _stub(long=True, signal=_RESISTANCE, legs=4)
    _CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert _orders(calls) == [("close", _INSTRUMENT, True)]
    assert stub._submitted_entries == 0


def test_v3_long_stop_uses_actual_average_entry_boundary():
    edge = 100.0 * (100.0 - _STOP_PCT) / 100.0
    stub, calls, _ = _stub(long=True, avg_px_open=100.0, legs=3)
    _CLS.on_bar(stub, _market_bar(101.0, edge + 0.01, 100.0))
    assert _orders(calls) == []
    _CLS.on_bar(stub, _market_bar(101.0, edge, 100.0))
    assert _orders(calls) == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._submitted_entries == 0


def test_v3_stop_exit_does_not_add_leg_on_same_bar():
    edge = 100.0 * (100.0 - _STOP_PCT) / 100.0
    stub, calls, _ = _stub(long=True, signal=_SUPPORT, avg_px_open=100.0)
    _CLS.on_bar(stub, _market_bar(101.0, edge - 1.0, edge))
    assert not [c for c in calls if c[0] == "enter"]


def test_v3_restart_stop_rebuilt_from_average_entry():
    stub, calls, _ = _stub(long=True, avg_px_open=200.0)
    _CLS.on_bar(stub, _market_bar(201.0, 200.0 * (100.0 - _STOP_PCT) / 100.0, 190.0))
    assert _orders(calls) == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]


def test_v3_restart_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _stub(long=True, open_positions=[])
    _CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert _orders(calls) == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(pending=True, signal=_SUPPORT)
    stub._exit_pending = True
    _CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False
    assert _orders(calls)[-1] == ("enter", _Side.BUY, 100.0)


if __name__ == "__main__":
    unittest.main()
