"""Pure contracts for the Pretty Good Oscillator trend strategy."""

from __future__ import annotations

import math
import json
from pathlib import Path
import unittest

from strategies.pretty_good_oscillator_trend.strategy import (
    PrettyGoodOscillator,
    PrettyGoodOscillatorTrend,
    PrettyGoodOscillatorTrendConfig,
    pgo_cross_actions,
    validate_parameters,
)


class PrettyGoodOscillatorTrendTests(unittest.TestCase):
    def test_pgo_uses_rolling_sma_and_wilder_atr_without_lookahead(self) -> None:
        state = PrettyGoodOscillator(4)
        bars = [
            (10.0, 8.0, 9.0),
            (11.0, 9.0, 10.0),
            (12.0, 10.0, 11.0),
            (13.0, 11.0, 12.0),
        ]
        values = [state.update(*bar) for bar in bars]
        self.assertEqual(values[:3], [None, None, None])
        self.assertAlmostEqual(values[3], 0.75)
        self.assertAlmostEqual(state.update(14.0, 12.0, 13.0), 0.75)

    def test_pgo_flat_market_is_finite_and_zero(self) -> None:
        state = PrettyGoodOscillator(4)
        values = [state.update(100.0, 100.0, 100.0) for _ in range(5)]
        self.assertEqual(values[-1], 0.0)
        self.assertTrue(math.isfinite(values[-1]))

    def test_pgo_rejects_short_period_and_non_finite_bars(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least 4"):
            PrettyGoodOscillator(3)
        with self.assertRaisesRegex(ValueError, "finite"):
            PrettyGoodOscillator(4).update(10.0, 9.0, math.nan)

    def test_parameters_require_ordered_thresholds_and_bounded_exposure(self) -> None:
        validate_parameters(4, 100, 1.5, 0.5, 0.5)
        invalid = [
            (3, 100, 1.5, 0.5, 0.5),
            (4, 3, 1.5, 0.5, 0.5),
            (4, 100, 1.5, -0.1, 0.5),
            (4, 100, 1.5, 1.5, 0.5),
            (4, 100, 1.5, 0.5, 0.0),
            (4, 100, 1.5, 0.5, 1.01),
        ]
        for arguments in invalid:
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                validate_parameters(*arguments)

    def test_completed_cross_enters_only_with_matching_ema_regime(self) -> None:
        self.assertEqual(
            pgo_cross_actions(0.8, 1.2, 101.0, 100.0, False, False, 1.0, 0.5),
            (False, "LONG"),
        )
        self.assertEqual(
            pgo_cross_actions(-0.8, -1.2, 99.0, 100.0, False, False, 1.0, 0.5),
            (False, "SHORT"),
        )
        self.assertEqual(
            pgo_cross_actions(0.8, 1.2, 99.0, 100.0, False, False, 1.0, 0.5),
            (False, None),
        )

    def test_exit_and_same_bar_opposite_reversal_are_explicit(self) -> None:
        self.assertEqual(
            pgo_cross_actions(0.7, 0.4, 101.0, 100.0, True, False, 1.0, 0.5),
            (True, None),
        )
        self.assertEqual(
            pgo_cross_actions(-0.7, -0.4, 99.0, 100.0, False, True, 1.0, 0.5),
            (True, None),
        )
        self.assertEqual(
            pgo_cross_actions(-0.8, -1.2, 99.0, 100.0, True, False, 1.0, 0.5),
            (True, "SHORT"),
        )
        self.assertEqual(
            pgo_cross_actions(0.8, 1.2, 101.0, 100.0, False, True, 1.0, 0.5),
            (True, "LONG"),
        )

    def test_strategy_exports_native_config_and_adapter(self) -> None:
        self.assertEqual(
            PrettyGoodOscillatorTrendConfig.__name__,
            "PrettyGoodOscillatorTrendConfig",
        )
        self.assertEqual(
            PrettyGoodOscillatorTrend.__name__,
            "PrettyGoodOscillatorTrend",
        )

    def test_default_preset_locks_native_backtest_contract(self) -> None:
        preset = json.loads(
            (Path(__file__).parents[1] / "configs" / "default.json").read_text(
                encoding="utf-8",
            )
        )
        strategy = preset["strategy"]
        self.assertEqual(strategy["instrument_id"], "ETHUSDT-PERP.BINANCE")
        self.assertEqual(
            strategy["bar_type"],
            "ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
        )
        self.assertEqual(strategy["pgo_period"], 32)
        self.assertEqual(strategy["ema_period"], 300)
        self.assertEqual(strategy["entry_threshold"], 1.5)
        self.assertEqual(strategy["exit_threshold"], 0.5)
        self.assertEqual(strategy["order_fraction"], 0.6)
        venue = preset["backtest"]["venues"]["BINANCE"]
        self.assertEqual(venue["starting_balance"], 10_000)
        self.assertEqual(venue["default_leverage"], 1.0)
        self.assertEqual(venue["maker_fee_bps"], 7.0)
        self.assertEqual(venue["taker_fee_bps"], 7.0)

    def test_publish_candidate_has_v2_manifest_and_one_six_file_run(self) -> None:
        strategy_dir = Path(__file__).parents[1]
        manifest = json.loads(
            (strategy_dir / "marketplace.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["manifest_version"], 2)
        self.assertEqual(manifest["slug"], "pretty-good-oscillator-trend")
        self.assertEqual(manifest["distribution"], "all")
        self.assertEqual(set(manifest["translations"]), {"ko", "zh-CN", "zh-TW"})
        for translation in manifest["translations"].values():
            self.assertEqual(set(translation), {"name", "summary", "description"})

        runs = strategy_dir / "runs"
        if not runs.is_dir():
            return  # run artifacts are not tracked in this repository
        run_dirs = [path for path in runs.iterdir() if path.is_dir()]
        self.assertEqual(len(run_dirs), 1)
        self.assertEqual(run_dirs[0].name, manifest["benchmark"]["run_id"])
        self.assertEqual(
            {path.name for path in run_dirs[0].iterdir() if path.is_file()},
            {
                "run.json",
                "metrics.json",
                "fills.csv",
                "positions.csv",
                "timeseries.json",
                "market_timeseries.json",
            },
        )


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

from strategies.pretty_good_oscillator_trend import strategy as _module  # noqa: E402

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.PrettyGoodOscillatorTrend
_CFG = _module.PrettyGoodOscillatorTrendConfig
_SLUG = "pretty-good-oscillator-trend"
_SIZER = "_qty"
_LEGACY_NOTIONAL = 0.6
_STOP_PARAMS = ['stop_loss_pct']
_INVALID = [{"order_fraction": 0.9}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}, {"exit_threshold": 1.5}]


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


def _market_bar(high, low, close, open_=None, volume=1.0, ts_event=0):
    return _NS(bar_type=_BarType.from_str(_preset()["strategy"]["bar_type"]), high=_value(high),
               low=_value(low), close=_value(close), open=_value(close if open_ is None else open_),
               volume=_value(volume), ts_event=ts_event)


def _orders(calls):
    return [c for c in calls if c[0] != "signal"]


_STOP_PCT = _preset()["strategy"]["stop_loss_pct"]
_BOUND = ("_stop_hit", "_latch_exit", "_reverse_to", "_try_deferred_entry", "_is_in_position",
          "on_position_closed", "on_order_canceled", "_risk_exit") + ()


def _stub(*, long=False, short=False, pending=False, signal=None, avg_px_open=100.0,
          open_positions=None):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "pending": pending, "signal": signal}
    stub = _NS(
        id="S-1", instrument=object(), signal_bar_type=_market_bar(1, 1, 1).bar_type,
        config=_NS(**{**_preset()["strategy"], "instrument_id": _INSTRUMENT,
                      "bar_type": _market_bar(1, 1, 1).bar_type}),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in _BOUND:
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    stub._update = lambda bar: state["signal"] or (0.0, 100.0)
    return stub, calls, state


def _on_bar(stub, bar):
    stub.previous_pgo = 0.0  # every stub bar is a fresh threshold cross
    _CLS.on_bar(stub, bar)


def _go_flat(state):
    state.update(long=False, short=False, positions=[])


def test_v3_signal_enters_from_flat_both_sides():
    stub, calls, _ = _stub(signal=(2.0, 50.0))
    _on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert _orders(calls) == [("enter", _Side.BUY, 100.0)]
    stub, calls, _ = _stub(signal=(-2.0, 150.0))
    _on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert _orders(calls) == [("enter", _Side.SELL, 100.0)]


def test_v3_same_side_signal_does_not_add_and_pending_blocks_entry():
    stub, calls, _ = _stub(long=True, signal=(2.0, 50.0))
    _on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert not [c for c in calls if c[0] == "enter"]
    stub, calls, _ = _stub(pending=True, signal=(2.0, 50.0))
    _on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert not [c for c in calls if c[0] == "enter"]


def test_v3_reversal_closes_first_and_opens_only_when_flat_without_pending():
    stub, calls, state = _stub(short=True, signal=(2.0, 50.0))
    _on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", _INSTRUMENT, True) in calls
    assert not [c for c in calls if c[0] == "enter"]
    assert stub._deferred_entry == (_Side.BUY, 100.0)
    stub.on_position_closed(None)  # still short: must not open
    assert not [c for c in calls if c[0] == "enter"]
    _go_flat(state)
    state["pending"] = True
    stub.on_order_canceled(None)
    assert not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    stub.on_position_closed(None)
    assert _orders(calls)[-1] == ("enter", _Side.BUY, 100.0)
    assert stub._deferred_entry is None


def test_v3_long_stop_uses_actual_average_entry_boundary():
    edge = 100.0 * (100.0 - _STOP_PCT) / 100.0
    stub, calls, _ = _stub(long=True, avg_px_open=100.0)
    _on_bar(stub, _market_bar(101.0, edge + 0.01, 100.0))
    assert _orders(calls) == []
    _on_bar(stub, _market_bar(101.0, edge, 100.0))
    assert _orders(calls) == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_v3_short_stop_uses_actual_average_entry_boundary():
    edge = 100.0 * (100.0 + _STOP_PCT) / 100.0
    stub, calls, _ = _stub(short=True, avg_px_open=100.0)
    _on_bar(stub, _market_bar(edge - 0.01, 99.0, 100.0))
    assert _orders(calls) == []
    _on_bar(stub, _market_bar(edge, 99.0, 100.0))
    assert _orders(calls) == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]


def test_v3_stop_exit_does_not_enter_or_reverse_on_same_bar():
    edge = 100.0 * (100.0 - _STOP_PCT) / 100.0
    stub, calls, _ = _stub(long=True, signal=(-2.0, 150.0), avg_px_open=100.0)
    _on_bar(stub, _market_bar(101.0, edge - 1.0, edge))
    assert not [c for c in calls if c[0] == "enter"]
    assert stub._deferred_entry is None


def test_v3_restart_stop_rebuilt_from_average_entry():
    # No in-memory stop state after restart: the level comes from the cached avg_px_open.
    stub, calls, _ = _stub(long=True, avg_px_open=200.0)
    _on_bar(stub, _market_bar(201.0, 200.0 * (100.0 - _STOP_PCT) / 100.0, 190.0))
    assert _orders(calls) == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]


def test_v3_restart_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _stub(long=True, open_positions=[])
    _on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert _orders(calls) == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(pending=True, signal=(2.0, 50.0))
    stub._exit_pending = True
    _on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False
    assert _orders(calls)[-1] == ("enter", _Side.BUY, 100.0)


if __name__ == "__main__":
    unittest.main()
