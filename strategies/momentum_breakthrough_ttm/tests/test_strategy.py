from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.momentum_breakthrough_ttm import MomentumBreakthroughTtm
from strategies.momentum_breakthrough_ttm import MomentumBreakthroughTtmConfig
from strategies.momentum_breakthrough_ttm.strategy import MomentumBreakthroughTtmState
from strategies.momentum_breakthrough_ttm.strategy import breakout_condition
from strategies.momentum_breakthrough_ttm.strategy import linear_regression_last
from strategies.momentum_breakthrough_ttm.strategy import population_std


STRATEGY_ROOT = Path(__file__).resolve().parents[1]
INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


class SourceSemanticsTests(unittest.TestCase):
    def test_fmz_defaults_are_represented_by_explicit_config(self) -> None:
        config = MomentumBreakthroughTtmConfig(
            instrument_id=INSTRUMENT,
            bar_type=BAR_TYPE,
            ttm_length=20,
            bb_length=50,
            bb_multiplier=0.2,
            alert_level=0.1,
            impulse_level=0.75,
            show_range=False,
        )
        self.assertEqual(
            (
                config.ttm_length,
                config.bb_length,
                config.bb_multiplier,
                config.alert_level,
                config.impulse_level,
                config.show_range,
            ),
            (20, 50, 0.2, 0.1, 0.75, False),
        )
        self.assertIsInstance(MomentumBreakthroughTtm(config), Strategy)

    def test_signal_direction_and_strict_thresholds_match_source(self) -> None:
        self.assertEqual(
            breakout_condition(rsi=60.0, bbi=0.16, oscillator=0.002, expanded=True),
            (True, False),
        )
        self.assertEqual(
            breakout_condition(rsi=40.0, bbi=-0.16, oscillator=-0.002, expanded=True),
            (False, True),
        )
        self.assertEqual(
            breakout_condition(rsi=50.5, bbi=0.15, oscillator=0.001, expanded=True),
            (False, False),
        )

    def test_indicator_math_uses_population_deviation_and_last_regression_value(self) -> None:
        self.assertAlmostEqual(population_std([1.0, 2.0, 3.0]), (2.0 / 3.0) ** 0.5)
        self.assertAlmostEqual(linear_regression_last([1.0, 3.0, 5.0]), 5.0)

    def test_rising_edge_and_five_bar_close_lifecycle(self) -> None:
        state = MomentumBreakthroughTtmState(
            ttm_length=2,
            bb_length=2,
            bb_multiplier=0.2,
            rsi_period=2,
        )
        state.previous_long_condition = False
        state.long_pulses.extend([True, False, False, False, False])
        event = state.update(high=11.0, low=9.0, close=10.0, bar_key=1)
        self.assertIsNotNone(event)
        assert event is not None
        self.assertTrue(event.close_long)
        self.assertFalse(event.close_short)
        self.assertIsNone(state.update(high=11.0, low=9.0, close=10.0, bar_key=1))


class PackageContractTests(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        preset = json.loads(
            (STRATEGY_ROOT / "configs" / "default.json").read_text(encoding="utf-8"),
        )
        strategy_values = preset["strategy"]
        typed_values = strategy_values | {
            "instrument_id": InstrumentId.from_str(strategy_values["instrument_id"]),
            "bar_type": BarType.from_str(strategy_values["bar_type"]),
        }
        config = MomentumBreakthroughTtmConfig(**typed_values)
        self.assertIsInstance(MomentumBreakthroughTtm(config), MomentumBreakthroughTtm)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(market["instrument_id"], strategy_values["instrument_id"])
        self.assertEqual(market["bar_type"], strategy_values["bar_type"])
        self.assertEqual(market["venue"], "BINANCE")
        self.assertGreaterEqual(
            strategy_values["warmup_days"],
            max(strategy_values["bb_length"] + 1, 2 * strategy_values["ttm_length"] - 1),
        )

    def test_package_exports_exactly_one_config_and_strategy_subclass(self) -> None:
        import strategies.momentum_breakthrough_ttm as package

        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if issubclass(item, MomentumBreakthroughTtmConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(configs, [MomentumBreakthroughTtmConfig])
        self.assertEqual(strategies, [MomentumBreakthroughTtm])

    def test_marketplace_version_and_identity(self) -> None:
        manifest = json.loads((STRATEGY_ROOT / "marketplace.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["slug"], "momentum-breakthrough-ttm")
        version = tuple(int(part) for part in manifest["version"].split("."))
        self.assertGreaterEqual(version, (0, 1, 0))
        self.assertEqual(manifest["markets"]["timeframes"], ["1-day"])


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

from strategies.momentum_breakthrough_ttm import strategy as _module

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.MomentumBreakthroughTtm
_CFG = _module.MomentumBreakthroughTtmConfig
_SLUG = "momentum-breakthrough-ttm"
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
        result = _CLS._quantity(stub, 100.0)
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
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(0.0061133)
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


def _stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None, **cfg):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "pending": pending}
    stub = _NS(
        id="S-1", instrument=object(),
        config=_NS(**{**_preset()["strategy"], "instrument_id": _INSTRUMENT, **cfg}),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_reverse"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    return stub, calls, state


def _trade(stub, bar, signal):
    _CLS._trade(stub, bar, *TRADE_ARGS[signal])


def test_v3_flat_entries():
    stub, calls, _ = _stub()
    _trade(stub, _market_bar(101.0, 99.0, 100.0), "long")
    assert calls == [("enter", _Side.BUY, 100.0)]
    stub, calls, _ = _stub()
    _trade(stub, _market_bar(101.0, 99.0, 100.0), "short")
    assert calls == [("enter", _Side.SELL, 100.0)]
    stub, calls, _ = _stub(pending=True)
    _trade(stub, _market_bar(101.0, 99.0, 100.0), "long")
    assert calls == []


def test_v3_reversal_does_not_open_while_opposite_side_is_open():
    stub, calls, state = _stub(long=True)
    _trade(stub, _market_bar(101.0, 99.0, 100.0), "short")
    assert calls == [("close", _INSTRUMENT, True)]
    assert stub._deferred_entry == (_Side.SELL, 100.0)
    event = _NS(instrument_id=_INSTRUMENT)
    _CLS.on_position_closed(stub, event)
    assert not [c for c in calls if c[0] == "enter"] and stub._deferred_entry is None
    stub._deferred_entry = (_Side.SELL, 100.0)
    state["positions"], state["pending"] = [], True
    _CLS.on_position_closed(stub, event)
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (_Side.SELL, 100.0)
    state["pending"] = False
    _CLS.on_position_closed(stub, event)
    assert calls[-1] == ("enter", _Side.SELL, 100.0)


def test_v3_long_and_short_stop_cancel_close_reduce_only_and_latch():
    pct = _preset()["strategy"]["stop_loss_pct"]
    stub, calls, _ = _stub(long=True)
    _trade(stub, _market_bar(101.0, 100.0 - pct + 0.01, 100.0), "none")
    assert calls == [] and stub._exit_pending is False
    _trade(stub, _market_bar(101.0, 100.0 - pct, 100.0 - pct), "short")
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None
    stub, calls, _ = _stub(short=True)
    _trade(stub, _market_bar(100.0 + pct, 99.0, 100.0 + pct), "long")
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_v3_restart_position_stop_rebuilt_from_avg_px_open_or_closed():
    pct = _preset()["strategy"]["stop_loss_pct"]
    stub, calls, _ = _stub(long=True, avg_px_open=200.0)
    _trade(stub, _market_bar(201.0, 200.0 * (1 - pct / 100.0), 199.0), "none")
    assert ("close", _INSTRUMENT, True) in calls and stub._exit_pending is True
    stub, calls, _ = _stub(short=True, open_positions=[])
    _trade(stub, _market_bar(101.0, 99.0, 100.0), "none")
    assert ("close", _INSTRUMENT, True) in calls and stub._exit_pending is True


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(pending=True)
    stub._exit_pending = True
    _trade(stub, _market_bar(101.0, 99.0, 100.0), "long")
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _trade(stub, _market_bar(101.0, 99.0, 100.0), "long")
    assert stub._exit_pending is False and calls[-1] == ("enter", _Side.BUY, 100.0)


@_pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.99, "max_total_exposure_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _CLS(_config(**overrides))


TRADE_ARGS = {"long": (_module.SignalEvent(enter_long=True),), "short": (_module.SignalEvent(enter_short=True),), "none": (_module.SignalEvent(),)}


def test_v3_same_side_pulse_adds_one_sized_leg_and_five_bar_close_is_reduce_only():
    stub, calls, _ = _stub(long=True)
    _trade(stub, _market_bar(101.0, 99.0, 100.0), "long")
    assert calls == [("enter", _Side.BUY, 100.0)]
    stub, calls, _ = _stub(long=True)
    _CLS._trade(stub, _market_bar(101.0, 99.0, 100.0), _module.SignalEvent(close_long=True, enter_long=True))
    assert calls == [("close", _INSTRUMENT, True)]


def test_v3_last_allowed_leg_succeeds_and_next_leg_rejected(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    cfg = stub.config
    leg = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    assert _size(stub, gross=leg * (_module.MAX_SOURCE_LEGS - 1)) is not None
    assert _event(capsys)["event"] == "order_sizing.approved"
    assert _size(stub, gross=leg * _module.MAX_SOURCE_LEGS) is None
    event = _event(capsys)
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def test_v3_leg_invariant_rejects_envelope_below_max_legs():
    cfg = _preset()["strategy"]
    with _pytest.raises(ValueError):
        _CLS(_config(max_total_exposure_fraction=cfg["order_fraction"] * 2))
