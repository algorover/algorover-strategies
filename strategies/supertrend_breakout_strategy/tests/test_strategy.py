import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.supertrend_breakout_strategy import SupertrendBreakoutStrategy
from strategies.supertrend_breakout_strategy import SupertrendBreakoutStrategyConfig
from strategies.supertrend_breakout_strategy.strategy import _fixed_point_exit_hit
from strategies.supertrend_breakout_strategy.strategy import _source_signals


class SupertrendBreakoutStrategyTests(unittest.TestCase):
    def test_fmz_defaults_are_preserved_by_explicit_config(self):
        config = SupertrendBreakoutStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL",
            ),
        )

        self.assertEqual(config.atr_length, 10)
        self.assertEqual(config.multiplier, 3.0)
        self.assertEqual(config.target_points, 100.0)
        self.assertEqual(config.stop_loss_points, 50.0)
        self.assertEqual(config.order_fraction, 0.0186)
        strategy = SupertrendBreakoutStrategy(config)
        self.assertEqual(strategy.atr.period, 10)

    def test_source_signal_formula_preserves_both_conditions(self):
        result = _source_signals(
            previous_uptrend=True,
            previous_downtrend=True,
            close=100.0,
            upper_band=110.0,
            lower_band=90.0,
        )

        self.assertEqual(result, (True, True, True, True))

    def test_source_signal_requires_prior_initialized_state(self):
        result = _source_signals(
            previous_uptrend=None,
            previous_downtrend=None,
            close=100.0,
            upper_band=110.0,
            lower_band=90.0,
        )

        self.assertEqual(result, (True, True, False, False))

    def test_fixed_point_exits_are_symmetric(self):
        self.assertTrue(
            _fixed_point_exit_hit(
                entry_price=100.0,
                high=201.0,
                low=99.0,
                is_long=True,
                target_points=100.0,
                stop_loss_points=50.0,
            ),
        )
        self.assertTrue(
            _fixed_point_exit_hit(
                entry_price=100.0,
                high=151.0,
                low=99.0,
                is_long=False,
                target_points=100.0,
                stop_loss_points=50.0,
            ),
        )
        self.assertFalse(
            _fixed_point_exit_hit(
                entry_price=100.0,
                high=149.0,
                low=51.0,
                is_long=False,
                target_points=100.0,
                stop_loss_points=50.0,
            ),
        )

    def test_recommended_preset_is_loadable_and_consistent(self):
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = SupertrendBreakoutStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            atr_length=strategy_values["atr_length"],
            multiplier=strategy_values["multiplier"],
            target_points=strategy_values["target_points"],
            stop_loss_points=strategy_values["stop_loss_points"],
            initial_capital=strategy_values["initial_capital"],
            order_fraction=strategy_values["order_fraction"],
            max_total_exposure_fraction=strategy_values["max_total_exposure_fraction"],
            warmup_days=strategy_values["warmup_days"],
        )

        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertEqual(config.bar_type.spec.step, 4)
        self.assertGreaterEqual(config.warmup_days * 6, config.atr_length)

    def test_package_exports_and_discovery(self):
        package = __import__("strategies.supertrend_breakout_strategy", fromlist=["*"])
        descriptor = resolve_strategy("supertrend_breakout_strategy", strategies_root=Path(__file__).resolve().parents[2])

        self.assertEqual(
            package.__all__,
            ["SupertrendBreakoutStrategy", "SupertrendBreakoutStrategyConfig"],
        )
        self.assertIs(descriptor.config_cls, SupertrendBreakoutStrategyConfig)
        self.assertIs(descriptor.strategy_cls, SupertrendBreakoutStrategy)



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.supertrend_breakout_strategy import strategy as _module
from strategies.supertrend_breakout_strategy.strategy import SupertrendBreakoutStrategy as _Strategy
from strategies.supertrend_breakout_strategy.strategy import SupertrendBreakoutStrategyConfig as _Config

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
    assert event["strategy_slug"] == "supertrend-breakout-strategy"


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
    {"stop_loss_points": 0.001},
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
    assert profile["shorting_required"] is True
    # Source sizing mapping.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.0186)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_points"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- reversal, stop, restart and latch behaviour -----------------------------------

_INSTR = "X-PERP.BINANCE"


def _mbar(high=101.0, low=99.0, close=100.0, open_=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=10**18)


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _closed():
    return _NS(instrument_id=_INSTR)


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def _stub(*, long=False, short=False, avg=2000.0, record=True, pending=False, signal=(False, False)):
    calls = []
    live = {"long": long, "short": short, "pending": pending, "signal": signal,
            "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=object(), atr=_NS(initialized=True),
        config=_NS(instrument_id=_INSTR, bar_type="BT", target_points=100.0, stop_loss_points=50.0),
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _update=lambda bar: live["signal"],
        _has_pending=lambda: live["pending"],
        _has_inflight_order=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_apply_fixed_point_exit", "_latch_exit", "_is_flat"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def test_flat_signal_enters_and_short_wins_when_both_fire():
    stub, calls, live = _stub(signal=(True, False))
    _Strategy.on_bar(stub, _mbar(high=2001.0, low=1999.0, close=2000.0))
    assert calls == [("enter", _Side.BUY, 2000.0)]
    stub, calls, _ = _stub(signal=(True, True))
    _Strategy.on_bar(stub, _mbar(high=2001.0, low=1999.0, close=2000.0))
    assert calls == [("enter", _Side.SELL, 2000.0)]


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live = _stub(short=True, signal=(True, False))
    _Strategy.on_bar(stub, _mbar(high=2001.0, low=1999.0, close=2000.0))
    assert calls == [("close", True)] and stub._deferred_entry == (_Side.BUY, 2000.0)
    _Strategy.on_position_closed(stub, _closed())  # still short -> no entry
    assert not _entries(calls)
    _flat(live)
    live["pending"] = True
    stub._deferred_entry = (_Side.BUY, 2000.0)
    _Strategy.on_position_closed(stub, _closed())
    assert not _entries(calls)
    live["pending"] = False
    stub._deferred_entry = (_Side.BUY, 2000.0)
    _Strategy.on_position_closed(stub, _closed())
    assert _entries(calls) == [("enter", _Side.BUY, 2000.0)]


def test_fixed_point_stop_from_actual_fill_latches_reduce_only_close():
    stub, calls, live = _stub(long=True)
    _Strategy.on_bar(stub, _mbar(high=2001.0, low=1950.01, close=1990.0))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=2001.0, low=1950.0, close=1990.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    live["signal"] = (True, False)
    _Strategy.on_bar(stub, _mbar(high=2001.0, low=1999.0, close=2000.0))
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    live["signal"] = (False, False)
    _Strategy.on_bar(stub, _mbar(high=2001.0, low=1999.0, close=2000.0))
    assert not stub._exit_pending and not _entries(calls)


def test_short_fixed_point_stop_and_restart_uses_avg_px_open():
    stub, calls, _ = _stub(short=True, avg=3000.0)
    _Strategy.on_bar(stub, _mbar(high=3049.99, low=2999.0, close=3000.0))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=3050.0, low=2999.0, close=3000.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(long=True, record=False)
    _Strategy.on_bar(stub, _mbar(high=2001.0, low=1999.0, close=2000.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_same_side_signal_does_not_add():
    stub, calls, _ = _stub(long=True, signal=(True, False))
    _Strategy.on_bar(stub, _mbar(high=2001.0, low=1999.0, close=2000.0))
    assert calls == []


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(long=True)
    stub.unsubscribe_bars = lambda bt: calls.append(("unsubscribe",))
    _Strategy.on_stop(stub)
    assert calls == [("cancel",), ("close", True), ("unsubscribe",)]


if __name__ == "__main__":
    unittest.main()
