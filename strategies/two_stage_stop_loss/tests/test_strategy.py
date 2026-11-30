import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.two_stage_stop_loss import TwoStageStopLoss, TwoStageStopLossConfig
from strategies.two_stage_stop_loss.strategy import ExitAction


class TwoStageStopLossTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = TwoStageStopLossConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            take_profit_1_points=200.0,
            take_profit_2_points=500.0,
            stop_loss_points=200.0,
            use_stochastic_thresholds=True,
        )
        strategy = TwoStageStopLoss(config)
        self.assertEqual(float(strategy.config.take_profit_1_points), 200.0)
        self.assertEqual(float(strategy.config.take_profit_2_points), 500.0)
        self.assertEqual(float(strategy.config.stop_loss_points), 200.0)
        self.assertTrue(strategy.config.use_stochastic_thresholds)

    def test_signal_direction_matches_pine_source(self):
        long_signal = TwoStageStopLoss.signal_from_values(
            low=79.0,
            high=90.0,
            lower_band=80.0,
            upper_band=120.0,
            previous_k=20.0,
            previous_d=21.0,
            current_k=22.0,
            current_d=21.0,
            use_thresholds=True,
            oversold=25.0,
            overbought=75.0,
        )
        short_signal = TwoStageStopLoss.signal_from_values(
            low=100.0,
            high=121.0,
            lower_band=80.0,
            upper_band=120.0,
            previous_k=80.0,
            previous_d=79.0,
            current_k=78.0,
            current_d=79.0,
            use_thresholds=True,
            oversold=25.0,
            overbought=75.0,
        )
        self.assertEqual(long_signal, (True, False))
        self.assertEqual(short_signal, (False, True))

    def test_threshold_switch_preserves_cross_and_band_requirements(self):
        signals = TwoStageStopLoss.signal_from_values(
            low=79.0,
            high=100.0,
            lower_band=80.0,
            upper_band=120.0,
            previous_k=50.0,
            previous_d=51.0,
            current_k=52.0,
            current_d=51.0,
            use_thresholds=False,
            oversold=25.0,
            overbought=75.0,
        )
        self.assertEqual(signals, (True, False))

    def test_exit_lifecycle_moves_from_tp1_to_break_even_stop(self):
        first_action = TwoStageStopLoss.exit_action(
            high=50210.0,
            low=49950.0,
            is_long=True,
            stop_price=49800.0,
            tp1_price=50200.0,
            tp2_price=50500.0,
            tp1_reached=False,
        )
        break_even_action = TwoStageStopLoss.exit_action(
            high=50300.0,
            low=49990.0,
            is_long=True,
            stop_price=50000.0,
            tp1_price=50200.0,
            tp2_price=50500.0,
            tp1_reached=True,
        )
        self.assertIs(first_action, ExitAction.PARTIAL_TP1)
        self.assertIs(break_even_action, ExitAction.FULL_STOP)

    def test_short_second_target_closes_remainder(self):
        action = TwoStageStopLoss.exit_action(
            high=49900.0,
            low=49490.0,
            is_long=False,
            stop_price=50000.0,
            tp1_price=49800.0,
            tp2_price=49500.0,
            tp1_reached=True,
        )
        self.assertIs(action, ExitAction.FULL_TP2)

    def test_recommended_preset_is_loadable_and_consistent(self):
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_values = dict(preset["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(
            strategy_values["instrument_id"],
        )
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = TwoStageStopLossConfig(**strategy_values)
        strategy = TwoStageStopLoss(config)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.take_profit_2_points, config.take_profit_1_points)
        self.assertGreater(config.warmup_days, 0)
        self.assertIsInstance(strategy, TwoStageStopLoss)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.two_stage_stop_loss import strategy as _module
from strategies.two_stage_stop_loss.strategy import TwoStageStopLoss as _Strategy
from strategies.two_stage_stop_loss.strategy import TwoStageStopLossConfig as _Config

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
    assert event["strategy_slug"] == "two-stage-stop-loss"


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
    assert len(calls) == 1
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
        assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue.get("default_leverage", 1.0) == strategy.config.leverage
            assert venue["starting_balance"] == strategy.config.initial_capital
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    # Source sizing mapping: source notional_fraction 0.25 at leverage 1.
    assert strategy.config.leverage * strategy.config.order_fraction * strategy.config.initial_capital == \
        pytest.approx(1000 * 1 * 0.25)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert [d["name"] for d in manifest["parameter_definitions"]] == list(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert definitions["stop_loss_points"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(text) <= 256 for text in manifest["limitations"] + manifest["capabilities"])


# --- V3 routing, stop, restart and latch behaviour ---------------------------------

from strategies.two_stage_stop_loss.strategy import ExitAction as _ExitAction

_INSTR = "X-PERP.BINANCE"
_PCT = _v3_preset()["strategy"]["stop_loss_pct"]


def _mbar(high=101.0, low=99.0, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close), ts_event=10**18)


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, signal=(False, False), entry=0.0):
    calls = []
    live = {"long": long, "short": short, "pending": pending,
            "positions": [_NS(avg_px_open=avg, quantity=_NS(as_double=lambda: 2.0))] if (long or short) and record else []}
    stub = _NS(
        id="S-1", instrument=object(), signal_bar_type="BT",
        config=_NS(instrument_id=_INSTR, stop_loss_pct=_PCT, stop_loss_points=200.0,
                   take_profit_1_points=200.0, take_profit_2_points=500.0),
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"]),
        _next_long_signal=signal[0], _next_short_signal=signal[1],
        _advance_indicators=lambda bar: None,
        _exit_pending=False, _deferred_entry=None,
        _entry_price=entry, _stop_price=0.0, _tp1_price=0.0, _tp2_price=0.0, _tp1_reached=False,
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _open=lambda side, price: calls.append(("open", side, price)),
        _reduce_half=lambda is_long: calls.append(("half", is_long)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_on_flat", "_manage_exit", "_prepare_exit_prices",
                 "_clear_exit_state", "_average_entry", "exit_action"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub) if name != "exit_action" else _Strategy.exit_action)
    return stub, calls, live


def _opens(calls):
    return [c for c in calls if c[0] == "open"]


def test_flat_long_signal_opens_through_sizing_path():
    stub, calls, _ = _stub(signal=(True, False))
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("open", _Side.BUY, 100.0)]


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live = _stub(short=True, signal=(True, False), avg=100.0)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("close", True)] and stub._deferred_entry == (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))  # still short
    assert not _opens(calls)
    live.update(short=False, positions=[])
    stub._deferred_entry = (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))
    assert _opens(calls) == [("open", _Side.BUY, 100.0)]


def test_percent_stop_from_actual_fill_latches_until_flat():
    stub, calls, live = _stub(long=True, entry=100.0)
    stub._stop_price, stub._tp1_price, stub._tp2_price = -100.0, 300.0, 600.0
    _Strategy.on_bar(stub, _mbar(low=100.0 - _PCT + 0.01))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(low=100.0 - _PCT))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    live.update(long=False, positions=[], pending=True)
    stub._next_long_signal = True
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not _opens(calls)
    live["pending"] = False
    stub._next_long_signal = False
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and not _opens(calls)


def test_short_percent_stop_at_exact_boundary():
    stub, calls, _ = _stub(short=True, entry=100.0)
    stub._stop_price, stub._tp1_price, stub._tp2_price = 300.0, -100.0, -400.0
    _Strategy.on_bar(stub, _mbar(high=100.0 + _PCT - 0.01))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=100.0 + _PCT))
    assert calls == [("cancel",), ("close", True)]


def test_point_stop_latches_reduce_only_close():
    stub, calls, _ = _stub(long=True, entry=100.0)
    stub._stop_price, stub._tp1_price, stub._tp2_price = 99.5, 300.0, 600.0
    _Strategy.on_bar(stub, _mbar(low=99.5))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_tp1_reduces_half_reduce_only_and_moves_stop_to_entry():
    stub, calls, _ = _stub(long=True, entry=100.0)
    stub._stop_price, stub._tp1_price, stub._tp2_price = 50.0, 100.5, 600.0
    _Strategy.on_bar(stub, _mbar(high=101.0))
    assert calls == [("half", True)] and stub._stop_price == 100.0 and stub._tp1_reached


def test_restart_rebuilds_exit_levels_from_avg_px_open():
    stub, calls, _ = _stub(long=True, avg=50.0, entry=0.0)
    _Strategy.on_bar(stub, _mbar(high=51.0, low=49.0, close=50.0))
    assert calls == []
    assert stub._entry_price == 50.0 and stub._stop_price == 50.0 - 200.0 and stub._tp2_price == 550.0


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(long=True, record=False)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True, signal=(True, False))
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(long=True)
    stub.unsubscribe_bars = lambda bt: calls.append(("unsubscribe",))
    _Strategy.on_stop(stub)
    assert calls == [("cancel",), ("close", True), ("unsubscribe",)]


if __name__ == "__main__":
    unittest.main()
