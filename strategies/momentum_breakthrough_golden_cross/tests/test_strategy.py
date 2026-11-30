import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.momentum_breakthrough_golden_cross import MomentumBreakthroughGoldenCross
from strategies.momentum_breakthrough_golden_cross import MomentumBreakthroughGoldenCrossConfig


class MomentumBreakthroughGoldenCrossTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = MomentumBreakthroughGoldenCrossConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            fast_length=5,
            slow_length=13,
            signal_length=9,
            ema_length=21,
            rsi_length=14,
            rsi_overbought=50.0,
        )
        self.assertEqual(config.fast_length, 5)
        self.assertEqual(config.slow_length, 13)
        self.assertEqual(config.signal_length, 9)
        self.assertEqual(config.ema_length, 21)
        self.assertEqual(config.rsi_length, 14)
        self.assertEqual(config.rsi_overbought, 50.0)
        strategy = MomentumBreakthroughGoldenCross(config)
        self.assertIsInstance(strategy, MomentumBreakthroughGoldenCross)

    def test_signal_direction_and_cross_semantics(self) -> None:
        buy, sell = MomentumBreakthroughGoldenCross.signal_from_values(
            previous_macd=-0.1,
            macd=0.2,
            previous_close=101.0,
            close=102.0,
            previous_ema=100.0,
            ema=100.5,
            rsi=55.0,
            rsi_overbought=50.0,
            is_monday=True,
        )
        self.assertTrue(buy)
        self.assertFalse(sell)

        buy, sell = MomentumBreakthroughGoldenCross.signal_from_values(
            previous_macd=0.1,
            macd=-0.2,
            previous_close=101.0,
            close=99.0,
            previous_ema=100.0,
            ema=100.0,
            rsi=45.0,
            rsi_overbought=50.0,
            is_monday=False,
        )
        self.assertFalse(buy)
        self.assertTrue(sell)

    def test_entry_requires_monday_and_strict_rsi_threshold(self) -> None:
        common = {
            "previous_macd": -0.1,
            "macd": 0.1,
            "previous_close": 101.0,
            "close": 102.0,
            "previous_ema": 100.0,
            "ema": 100.5,
            "rsi_overbought": 50.0,
        }
        self.assertEqual(
            MomentumBreakthroughGoldenCross.signal_from_values(
                **common,
                rsi=50.0,
                is_monday=True,
            ),
            (False, False),
        )
        self.assertEqual(
            MomentumBreakthroughGoldenCross.signal_from_values(
                **common,
                rsi=51.0,
                is_monday=False,
            ),
            (False, False),
        )

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy_payload = dict(payload["strategy"])
        instrument_id = InstrumentId.from_str(strategy_payload.pop("instrument_id"))
        bar_type = BarType.from_str(strategy_payload.pop("bar_type"))
        config = MomentumBreakthroughGoldenCrossConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            **strategy_payload,
        )
        self.assertEqual(config.instrument_id, instrument_id)
        self.assertEqual(config.bar_type.instrument_id, instrument_id)
        self.assertLess(config.fast_length, config.slow_length)
        self.assertLessEqual(config.order_fraction, config.max_total_exposure_fraction)

    def test_local_discovery(self) -> None:
        descriptor = resolve_strategy(
            "momentum_breakthrough_golden_cross",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.config_cls, MomentumBreakthroughGoldenCrossConfig)
        self.assertIs(descriptor.strategy_cls, MomentumBreakthroughGoldenCross)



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

from strategies.momentum_breakthrough_golden_cross import strategy as _module  # noqa: E402

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.MomentumBreakthroughGoldenCross
_CFG = _module.MomentumBreakthroughGoldenCrossConfig
_SLUG = "momentum-breakthrough-golden-cross"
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
_BOUND = ("_stop_hit", "_latch_exit", "_is_in_position", "_risk_exit") + ()


def _stub(*, long=False, pending=False, avg_px_open=100.0, open_positions=None, **signal):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if long else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "pending": pending, **signal}
    bar_type = _market_bar(1, 1, 1).bar_type
    stub = _NS(
        id="S-1", instrument=object(), signal_bar_type=bar_type,
        config=_NS(**{**_preset()["strategy"], "instrument_id": _INSTRUMENT, "bar_type": bar_type}),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: False),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in _BOUND:
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    stub._advance = lambda bar: (state.get("entry", False), state.get("exit", False))
    return stub, calls, state


def test_v3_entry_only_from_flat_and_never_adds():
    stub, calls, _ = _stub(entry=True)
    _CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert _orders(calls) == [("enter", _Side.BUY, 100.0)]
    stub, calls, _ = _stub(long=True, entry=True)
    _CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert not [c for c in calls if c[0] == "enter"]
    stub, calls, _ = _stub(pending=True, entry=True)
    _CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def test_v3_signal_exit_is_reduce_only():
    stub, calls, _ = _stub(long=True, exit=True)
    _CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert _orders(calls) == [("close", _INSTRUMENT, True)]


def test_v3_long_stop_uses_actual_average_entry_boundary():
    edge = 100.0 * (100.0 - _STOP_PCT) / 100.0
    stub, calls, _ = _stub(long=True, avg_px_open=100.0)
    _CLS.on_bar(stub, _market_bar(101.0, edge + 0.01, 100.0))
    assert _orders(calls) == []
    _CLS.on_bar(stub, _market_bar(101.0, edge, 100.0))
    assert _orders(calls) == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_v3_stop_exit_does_not_enter_on_same_bar():
    stub, calls, _ = _stub(long=True, avg_px_open=100.0, entry=True)
    _CLS.on_bar(stub, _market_bar(101.0, 50.0, 60.0))
    assert not [c for c in calls if c[0] == "enter"]


def test_v3_restart_stop_rebuilt_from_average_entry_or_closed():
    stub, calls, _ = _stub(long=True, avg_px_open=200.0)
    _CLS.on_bar(stub, _market_bar(201.0, 200.0 * (100.0 - _STOP_PCT) / 100.0, 190.0))
    assert _orders(calls) == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    stub2, calls2, _ = _stub(long=True, open_positions=[])
    _CLS.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert _orders(calls2) == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub2._exit_pending is True


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(pending=True, entry=True)
    stub._exit_pending = True
    _CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False
    assert _orders(calls)[-1] == ("enter", _Side.BUY, 100.0)
