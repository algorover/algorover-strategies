from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.williams_vix_fix_strategy as strategy_package
from strategies.williams_vix_fix_strategy.strategy import _SignalState
from strategies.williams_vix_fix_strategy.strategy import WilliamsVixFixStrategy
from strategies.williams_vix_fix_strategy.strategy import WilliamsVixFixStrategyConfig


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def make_state(**overrides: float | int) -> _SignalState:
    """Build a compact signal state for deterministic formula tests."""
    values: dict[str, float | int] = {
        "stochastic_length": 2,
        "stochastic_k_smoothing": 1,
        "stochastic_d_smoothing": 2,
        "stochastic_overbought": 80.0,
        "wvf_lookback": 2,
        "band_length": 2,
        "band_multiplier": 2.0,
        "percentile_lookback": 2,
        "percentile_factor": 0.85,
        "long_term_lookback": 2,
        "medium_term_lookback": 1,
        "price_strength_lookback": 1,
    }
    values.update(overrides)
    return _SignalState(**values)


class PackageContractTests(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        exported = [getattr(strategy_package, name) for name in strategy_package.__all__]
        configs = [
            value
            for value in exported
            if isinstance(value, type)
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        strategies = [
            value
            for value in exported
            if isinstance(value, type)
            and issubclass(value, Strategy)
            and value is not Strategy
        ]
        self.assertEqual(len(configs), 1)
        self.assertEqual(len(strategies), 1)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        preset = json.loads((PACKAGE_ROOT / "configs/default.json").read_text())
        strategy = preset["strategy"]
        instrument_id = InstrumentId.from_str(strategy["instrument_id"])
        bar_type = BarType.from_str(strategy["bar_type"])
        config = WilliamsVixFixStrategyConfig(
            **{
                **strategy,
                "instrument_id": instrument_id,
                "bar_type": bar_type,
            }
        )
        self.assertEqual(bar_type.instrument_id, instrument_id)
        self.assertGreaterEqual(config.warmup_days, config.wvf_lookback)
        self.assertGreaterEqual(config.pyramiding, 1)

    def test_marketplace_preserves_assigned_version_and_source_bar(self) -> None:
        marketplace = json.loads((PACKAGE_ROOT / "marketplace.json").read_text())
        self.assertRegex(marketplace["version"], r"^\d+\.\d+\.\d+$")
        self.assertEqual(marketplace["markets"]["timeframes"], ["1-day"])


class SourceBehaviorTests(unittest.TestCase):
    def test_source_numeric_defaults_construct(self) -> None:
        config = WilliamsVixFixStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = WilliamsVixFixStrategy(config)
        self.assertEqual(config.stochastic_length, 14)
        self.assertEqual(config.stochastic_overbought, 80.0)
        self.assertEqual(config.stochastic_oversold, 20.0)
        self.assertEqual(config.rsi_length, 14)
        self.assertEqual(config.rsi_overbought, 70.0)
        self.assertEqual(config.rsi_oversold, 30.0)
        self.assertEqual(config.wvf_lookback, 22)
        self.assertEqual(config.band_length, 20)
        self.assertEqual(config.band_multiplier, 2.0)
        self.assertEqual(config.percentile_lookback, 50)
        self.assertEqual(config.percentile_factor, 0.85)
        self.assertEqual(config.long_term_lookback, 40)
        self.assertEqual(config.medium_term_lookback, 14)
        self.assertEqual(config.price_strength_lookback, 3)
        self.assertEqual(config.pyramiding, 9)
        self.assertIsNotNone(strategy)

    def test_wvf_uses_highest_close_and_current_low(self) -> None:
        state = make_state()
        state.update(100.0, 101.0, 90.0, 100.0)
        result = state.update(95.0, 96.0, 80.0, 90.0)
        self.assertEqual(result.wvf, 20.0)

    def test_filtered_entry_preserves_long_direction(self) -> None:
        state = make_state(band_multiplier=0.1, percentile_factor=0.9)
        bars = [
            (100.0, 101.0, 99.0, 100.0),
            (90.0, 91.0, 70.0, 80.0),
            (60.0, 70.0, 50.0, 60.0),
            (60.0, 71.0, 55.0, 71.0),
        ]
        results = [state.update(*bar) for bar in bars]
        self.assertFalse(results[2].enter_long)
        self.assertTrue(results[3].enter_long)

    def test_stochastic_exit_requires_upward_crossover_above_threshold(self) -> None:
        state = make_state(stochastic_d_smoothing=2)
        state.update(10.0, 10.0, 0.0, 9.0)
        state.update(10.0, 10.0, 0.0, 10.0)
        state.update(0.0, 10.0, 0.0, 0.0)
        result = state.update(10.0, 10.0, 0.0, 10.0)
        self.assertTrue(result.close_long)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.williams_vix_fix_strategy import strategy as _module
from strategies.williams_vix_fix_strategy.strategy import WilliamsVixFixStrategy as _Strategy
from strategies.williams_vix_fix_strategy.strategy import WilliamsVixFixStrategyConfig as _Config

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
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "williams-vix-fix-strategy"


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
    {"order_fraction": 0.9, "max_total_exposure_fraction": 0.8},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"pyramiding": 10},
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
        assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is False
    # Source sizing mapping: fixed 1 HYPE per leg at median close 61.133 over 2026-05-22..2026-08-20, 10000 x leverage 1.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.0061133)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(text) <= 256 for text in manifest["limitations"] + manifest["capabilities"])


def test_last_allowed_leg_succeeds_and_next_leg_rejected(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    leg = stub.config.initial_capital * stub.config.leverage * stub.config.order_fraction
    legs = stub.config.pyramiding
    assert _size(stub, gross=leg * (legs - 1)) is not None
    assert _event(capsys)["event"] == "order_sizing.approved"
    assert _size(stub, gross=leg * legs) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert _size(stub, gross=leg * (legs - 1), reserved=leg) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


# --- pyramid, exit, stop, restart and latch behaviour ------------------------------

from strategies.williams_vix_fix_strategy.strategy import _SignalResult

_INSTR = "X-PERP.BINANCE"
_PCT = _v3_preset()["strategy"]["stop_loss_pct"]
_ENTER = _SignalResult(True, False, None, None, None)
_EXIT = _SignalResult(False, True, None, None, None)
_NONE = _SignalResult(False, False, None, None, None)


def _mbar(high=101.0, low=99.0, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close))


def _stub(*, long=False, avg=100.0, record=True, pending=False, signal=_NONE, legs=0, qty=1.0):
    calls = []
    live = {"long": long, "pending": pending, "signal": signal, "qty": qty,
            "positions": [_NS(avg_px_open=avg, is_long=True)] if long and record else []}
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=object(),
        config=_NS(instrument_id=_INSTR, bar_type="BT", stop_loss_pct=_PCT,
                   pyramiding=_v3_preset()["strategy"]["pyramiding"]),
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: False),
        cache=_NS(positions_open=lambda **kw: live["positions"]),
        _exit_pending=False, _entry_count=legs,
        _update=lambda bar: live["signal"],
        _has_pending=lambda: live["pending"],
        _qty=lambda price: live["qty"],
        order_factory=_NS(market=lambda **kw: kw),
        submit_order=lambda order: calls.append(("enter", order["order_side"], order["quantity"])),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
    )
    for name in ("_stop_hit", "_latch_exit", "_submit_long"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def test_pyramid_adds_up_to_source_leg_limit():
    stub, calls, live = _stub(signal=_ENTER)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("enter", _Side.BUY, 1.0)] and stub._entry_count == 1
    live.update(long=True, positions=[_NS(avg_px_open=100.0, is_long=True)])
    for _ in range(stub.config.pyramiding + 2):
        _Strategy.on_bar(stub, _mbar())
    assert stub._entry_count == stub.config.pyramiding
    assert len(calls) == stub.config.pyramiding  # the next leg is never submitted


def test_rejected_leg_is_not_counted():
    stub, calls, _ = _stub(signal=_ENTER, qty=None)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [] and stub._entry_count == 0


def test_stochastic_exit_closes_reduce_only_and_resets_legs():
    stub, calls, _ = _stub(long=True, signal=_EXIT, legs=4)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("close", True)] and stub._entry_count == 0


def test_long_stop_from_actual_fill_latches_until_flat():
    stub, calls, live = _stub(long=True, legs=3)
    _Strategy.on_bar(stub, _mbar(low=100.0 - _PCT + 0.01))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(low=100.0 - _PCT))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    assert stub._entry_count == 0
    live.update(long=False, positions=[], pending=True, signal=_ENTER)
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    live.update(pending=False, signal=_NONE)
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and not [c for c in calls if c[0] == "enter"]


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _stub(long=True, avg=200.0)
    _Strategy.on_bar(stub, _mbar(high=201.0, low=200.0 - 2 * _PCT + 0.5, close=199.0))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=201.0, low=200.0 - 2 * _PCT, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(long=True, record=False)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True, signal=_ENTER)
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(long=True)
    stub.unsubscribe_bars = lambda bt: calls.append(("unsubscribe",))
    _Strategy.on_stop(stub)
    assert calls == [("cancel",), ("close", True), ("unsubscribe",)]


if __name__ == "__main__":
    unittest.main()
