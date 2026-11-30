import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy as _core_resolve_strategy
from strategies.relative_strength_strategy_based_on_price import (
    RelativeStrengthStrategyBasedOnPrice,
    RelativeStrengthStrategyBasedOnPriceConfig,
)


def resolve_strategy(name: str):
    return _core_resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


class RelativeStrengthStrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = RelativeStrengthStrategyBasedOnPriceConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            lookback=100,
            stop_range_multiplier=2.0,
        )
        self.assertEqual(config.lookback, 100)
        self.assertEqual(config.stop_range_multiplier, 2.0)

    def test_long_breakout_signal_preserves_inclusive_high(self) -> None:
        bars = tuple((9.0, 11.0, 8.0, 10.0, 1.0) for _ in range(99))
        bars += ((10.0, 13.0, 9.0, 12.5, 4.0),)
        state = RelativeStrengthStrategyBasedOnPrice._signal_from_window(
            bars,
            stop_range_multiplier=2.0,
        )
        self.assertTrue(state.long_entry)
        self.assertFalse(state.short_entry)
        self.assertAlmostEqual(state.stop_distance, 6.02)

    def test_short_breakout_signal_preserves_inclusive_low(self) -> None:
        bars = tuple((11.0, 12.0, 9.0, 10.0, 1.0) for _ in range(99))
        bars += ((10.0, 11.0, 7.0, 7.5, 4.0),)
        state = RelativeStrengthStrategyBasedOnPrice._signal_from_window(
            bars,
            stop_range_multiplier=2.0,
        )
        self.assertFalse(state.long_entry)
        self.assertTrue(state.short_entry)

    def test_zero_denominators_do_not_emit_signals(self) -> None:
        bars = tuple((10.0, 10.0, 10.0, 10.0, 0.0) for _ in range(100))
        state = RelativeStrengthStrategyBasedOnPrice._signal_from_window(
            bars,
            stop_range_multiplier=2.0,
        )
        self.assertFalse(state.long_entry)
        self.assertFalse(state.short_entry)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = RelativeStrengthStrategyBasedOnPriceConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            lookback=strategy["lookback"],
            stop_range_multiplier=strategy["stop_range_multiplier"],
            initial_capital=strategy["initial_capital"],
            leverage=strategy["leverage"],
            order_fraction=strategy["order_fraction"],
            max_equivalent_leverage=strategy["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy["max_total_exposure_fraction"],
            warmup_days=strategy["warmup_days"],
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreater(config.warmup_days * 24, config.lookback)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "relative_strength_strategy_based_on_price",
        )
        self.assertIs(descriptor.strategy_cls, RelativeStrengthStrategyBasedOnPrice)
        self.assertIs(descriptor.config_cls, RelativeStrengthStrategyBasedOnPriceConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.relative_strength_strategy_based_on_price import strategy as _module
from strategies.relative_strength_strategy_based_on_price.strategy import RelativeStrengthStrategyBasedOnPrice as _Strategy
from strategies.relative_strength_strategy_based_on_price.strategy import RelativeStrengthStrategyBasedOnPriceConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]


def _v3_preset(name: str = "default") -> dict:
    return _json.loads((_PACKAGE / f"configs/{name}.json").read_text())


def _v3_config(**overrides):
    from nautilus_trader.model.data import BarType
    from nautilus_trader.model.identifiers import InstrumentId

    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "relative-strength-strategy-based-on-price"


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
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


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.2},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
    {'stop_range_multiplier': 0.05},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _Strategy(_v3_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Source sizing mapping.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.1)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_range_multiplier"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- exits, restart and latch -------------------------------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTR = "HYPEUSDT-PERP.BINANCE"


def _state(long=False, short=False, ma=100.0, dist=2.0):
    return _module.SignalState(long_entry=long, short_entry=short, moving_average=ma, stop_distance=dist)


def _mbar(close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(close + 0.5), low=f(close - 0.5), close=f(close))


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, entry=0.0, state=None):
    calls = []
    live = {"long": long, "short": short, "pending": pending, "state": state or _state(),
            "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=object(),
        config=_NS(instrument_id=_INSTR),
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"]),
        _advance=lambda bar: live["state"], _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side)),
        _exit_pending=False, _entry_price=entry, _favorable_extreme=entry,
    )
    for name in ("_latch_exit", "_rebuild_entry", "_close_all"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def test_hard_stop_latches_reduce_only_close_without_entry():
    stub, calls, live = _stub(long=True, entry=100.0)
    _Strategy.on_bar(stub, _mbar(98.0))
    assert calls == []
    live["state"] = _state(long=True)
    _Strategy.on_bar(stub, _mbar(97.99))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    live.update(long=False, positions=[], pending=True)
    _Strategy.on_bar(stub, _mbar(100.0))
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    live["pending"] = False
    _Strategy.on_bar(stub, _mbar(100.0))
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _stub(short=True, avg=200.0)
    _Strategy.on_bar(stub, _mbar(202.0))
    assert calls == [] and stub._entry_price == 200.0
    _Strategy.on_bar(stub, _mbar(202.01))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(long=True, record=False)
    _Strategy.on_bar(stub, _mbar(100.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_opposite_signal_only_closes_and_never_opens_while_exposed():
    stub, calls, _ = _stub(short=True, entry=100.0, state=_state(long=True))
    _Strategy.on_bar(stub, _mbar(100.0))
    assert calls == [("cancel",), ("close", True)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True, state=_state(long=True))
    _Strategy.on_bar(stub, _mbar(100.0))
    assert calls == []


if __name__ == "__main__":
    unittest.main()
