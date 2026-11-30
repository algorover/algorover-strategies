import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy

from strategies.triple_standard_deviation_bollinger_breakout.strategy import (
    TripleStandardDeviationBollingerBreakout,
    TripleStandardDeviationBollingerBreakoutConfig,
    _bollinger_levels,
    _signal_for_close,
)


PACKAGE_ROOT = Path(__file__).parents[1]


class StrategyTests(unittest.TestCase):
    def test_fmz_source_defaults_construct_explicitly(self) -> None:
        config = TripleStandardDeviationBollingerBreakoutConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ma_period=100,
            upper_stddev=3.0,
            lower_stddev=1.0,
            leverage=2.0,
            order_fraction=1.0,
            max_equivalent_leverage=2.0,
            max_total_exposure_fraction=1.0,
            warmup_days=5,
        )
        self.assertEqual(config.ma_period, 100)
        self.assertEqual(config.upper_stddev, 3.0)
        self.assertEqual(config.lower_stddev, 1.0)
        self.assertEqual(config.leverage * config.order_fraction, 2.0)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs/default.json").read_text())
        config = TripleStandardDeviationBollingerBreakoutConfig(**payload["strategy"])
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, config.ma_period)
        self.assertFalse(payload["backtest"]["download"])

    def test_levels_use_population_deviation_like_pine_bands(self) -> None:
        levels = _bollinger_levels([1.0, 2.0, 3.0], 3, 3.0, 1.0)
        self.assertIsNotNone(levels)
        middle, upper, lower = levels
        self.assertAlmostEqual(middle, 2.0)
        self.assertAlmostEqual(upper, 2.0 + 3.0 * (2.0 / 3.0) ** 0.5)
        self.assertAlmostEqual(lower, 2.0 - (2.0 / 3.0) ** 0.5)

    def test_signals_preserve_long_only_position_lifecycle(self) -> None:
        breakout = [10.0, 10.0, 10.0, 15.0]
        selloff = [10.0, 10.0, 10.0, 5.0]
        self.assertEqual(_signal_for_close(breakout, 4, 1.0, 1.0, False), "enter")
        self.assertIsNone(_signal_for_close(breakout, 4, 1.0, 1.0, True))
        self.assertEqual(_signal_for_close(selloff, 4, 1.0, 1.0, True), "exit")
        self.assertIsNone(_signal_for_close(selloff, 4, 1.0, 1.0, False))

    def test_strict_breakout_does_not_fire_on_band_touch(self) -> None:
        self.assertIsNone(_signal_for_close([7.0, 7.0, 7.0], 3, 3.0, 1.0, False))
        self.assertIsNone(_signal_for_close([7.0, 7.0, 7.0], 3, 3.0, 1.0, True))

    def test_discovery_resolves_package_classes(self) -> None:
        descriptor = resolve_strategy(
            "triple_standard_deviation_bollinger_breakout",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.config_cls, TripleStandardDeviationBollingerBreakoutConfig)
        self.assertIs(descriptor.strategy_cls, TripleStandardDeviationBollingerBreakout)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.triple_standard_deviation_bollinger_breakout import strategy as _module
from strategies.triple_standard_deviation_bollinger_breakout.strategy import TripleStandardDeviationBollingerBreakout as _Strategy
from strategies.triple_standard_deviation_bollinger_breakout.strategy import TripleStandardDeviationBollingerBreakoutConfig as _Config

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
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "triple-standard-deviation-bollinger-breakout"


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
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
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
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue["default_leverage"] == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is False
    # Legacy notional_fraction 2.0 -> leverage x order_fraction.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(1.9)
    assert "notional_fraction" not in preset["strategy"]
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


# --- behaviour ----------------------------------------------------------------------

_INSTR = "X-PERP.BINANCE"


def _mbar(high=101.0, low=99.0, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close))


def _stub(*, long=False, avg=100.0, record=True, pending=False):
    from collections import deque

    calls = []
    live = {"long": long, "pending": pending,
            "positions": [_NS(avg_px_open=avg)] if long and record else []}
    stub = _NS(
        id="S-1", instrument=object(), _closes=deque(maxlen=60),
        config=_NS(instrument_id=_INSTR, bar_type="BT", stop_loss_pct=5.0, ma_period=50,
                   upper_stddev=3.0, lower_stddev=1.0),
        portfolio=_NS(is_net_long=lambda i: live["long"]),
        cache=_NS(positions_open=lambda **kw: live["positions"]),
        _exit_pending=False,
        _has_pending_order=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter_long=lambda price: calls.append(("enter", price)),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _run(stub, bar, signal=None):
    with _patch.object(_module, "_signal_for_close", return_value=signal) as sig:
        _Strategy.on_bar(stub, bar)
    return sig


def test_flat_breakout_enters_long():
    stub, calls, _ = _stub()
    _run(stub, _mbar(), "enter")
    assert calls == [("enter", 100.0)]


def test_existing_long_passes_position_to_signal():
    stub, calls, _ = _stub(long=True)
    sig = _run(stub, _mbar(), None)
    assert sig.call_args.args[-1] is True and calls == []


def test_band_exit_closes_reduce_only():
    stub, calls, _ = _stub(long=True)
    _run(stub, _mbar(), "exit")
    assert calls == [("close", True)]


def test_stop_from_actual_fill_latches_reduce_only_close():
    stub, calls, live = _stub(long=True)
    _run(stub, _mbar(low=95.01))
    assert calls == []
    _run(stub, _mbar(low=95.0), "enter")
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    live.update(long=False, positions=[], pending=True)
    _run(stub, _mbar(), "enter")
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    live["pending"] = False
    _run(stub, _mbar(), None)
    assert not stub._exit_pending and not [c for c in calls if c[0] == "enter"]


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _stub(long=True, avg=200.0)
    _run(stub, _mbar(high=201.0, low=190.5, close=199.0))
    assert calls == []
    _run(stub, _mbar(high=201.0, low=190.0, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(long=True, record=False)
    _run(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True)
    _run(stub, _mbar(), "enter")
    assert calls == []


def test_entry_rejected_by_sizing_submits_nothing():
    submitted = []
    stub = _NS(instrument=object(), _qty=lambda price: None, submit_order=submitted.append)
    _Strategy._enter_long(stub, 100.0)
    assert submitted == []


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(long=True)
    stub.unsubscribe_bars = lambda bt: calls.append(("unsubscribe",))
    _Strategy.on_stop(stub)
    assert calls == [("cancel",), ("close", True), ("unsubscribe",)]


if __name__ == "__main__":
    unittest.main()
