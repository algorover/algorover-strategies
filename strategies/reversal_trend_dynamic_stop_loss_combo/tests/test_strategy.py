from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.reversal_trend_dynamic_stop_loss_combo.strategy import ComboSignalState
from strategies.reversal_trend_dynamic_stop_loss_combo.strategy import ReversalTrendDynamicStopLossCombo
from strategies.reversal_trend_dynamic_stop_loss_combo.strategy import ReversalTrendDynamicStopLossComboConfig
from strategies.reversal_trend_dynamic_stop_loss_combo.strategy import combined_signal
from strategies.reversal_trend_dynamic_stop_loss_combo.strategy import kase_direction
from strategies.reversal_trend_dynamic_stop_loss_combo.strategy import reversal_transition


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


class ReversalTrendDynamicStopLossComboTests(unittest.TestCase):
    def test_fmz_defaults_construct_strategy(self) -> None:
        config = ReversalTrendDynamicStopLossComboConfig(
            instrument_id=INSTRUMENT,
            bar_type=BAR_TYPE,
            length=14,
            k_smoothing=1,
            d_length=3,
            level=50.0,
            kds_length=30,
            kds_level=4,
            reverse=False,
            order_fraction=1.0,
            warmup_days=3,
        )
        strategy = ReversalTrendDynamicStopLossCombo(config)
        self.assertEqual(strategy.config.length, 14)
        self.assertEqual(strategy.config.kds_level, 4)
        self.assertFalse(strategy.config.reverse)

    def test_reversal_state_preserves_fmz_direction_and_persistence(self) -> None:
        long_state = reversal_transition(
            0,
            close_two_bars_ago=80.0,
            previous_close=90.0,
            close=95.0,
            fast=60.0,
            slow=70.0,
            level=50.0,
        )
        self.assertEqual(long_state, 1)
        self.assertEqual(
            reversal_transition(
                long_state,
                close_two_bars_ago=90.0,
                previous_close=95.0,
                close=96.0,
                fast=55.0,
                slow=55.0,
                level=50.0,
            ),
            1,
        )
        self.assertEqual(
            reversal_transition(
                0,
                close_two_bars_ago=90.0,
                previous_close=80.0,
                close=75.0,
                fast=40.0,
                slow=30.0,
                level=50.0,
            ),
            -1,
        )

    def test_kase_and_combination_match_pine_lifecycle(self) -> None:
        self.assertEqual(kase_direction(99.0, 100.0), -1)
        self.assertEqual(kase_direction(100.0, 100.0), 1)
        self.assertEqual(combined_signal(1, 1), 1)
        self.assertEqual(combined_signal(-1, -1), -1)
        self.assertEqual(combined_signal(1, -1), 0)
        self.assertEqual(combined_signal(1, 1, reverse=True), -1)

    def test_state_warms_up_without_emitting_early_signal(self) -> None:
        state = ComboSignalState(
            length=14,
            k_smoothing=1,
            d_length=3,
            level=50.0,
            kds_length=30,
            kds_level=4,
            reverse=False,
        )
        outputs = [
            state.update(high=101.0 + index, low=99.0 + index, close=100.0 + index)
            for index in range(51)
        ]
        self.assertTrue(all(output is None for output in outputs))
        self.assertIsNotNone(state.update(high=152.0, low=150.0, close=151.0))

    def test_invalid_configuration_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ReversalTrendDynamicStopLossCombo(
                ReversalTrendDynamicStopLossComboConfig(
                    instrument_id=INSTRUMENT,
                    bar_type=BAR_TYPE,
                    kds_level=5,
                ),
            )
        with self.assertRaises(ValueError):
            ReversalTrendDynamicStopLossCombo(
                ReversalTrendDynamicStopLossComboConfig(
                    instrument_id=INSTRUMENT,
                    bar_type=BAR_TYPE,
                    warmup_days=1,
                ),
            )

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = dict(payload["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        strategy = ReversalTrendDynamicStopLossCombo(
            ReversalTrendDynamicStopLossComboConfig(**strategy_values),
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(strategy.config.instrument_id, strategy.config.bar_type.instrument_id)
        self.assertEqual(market["instrument_id"], str(strategy.config.instrument_id))
        self.assertEqual(market["bar_type"], str(strategy.config.bar_type))

    def test_local_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "reversal_trend_dynamic_stop_loss_combo",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, ReversalTrendDynamicStopLossCombo)
        self.assertIs(descriptor.config_cls, ReversalTrendDynamicStopLossComboConfig)


import json  # noqa: E402,F811
from pathlib import Path  # noqa: E402,F811

from nautilus_trader.model.data import BarType  # noqa: E402,F811
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402,F811

from strategies.reversal_trend_dynamic_stop_loss_combo import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.ReversalTrendDynamicStopLossCombo
CONFIG_CLS = strategy_module.ReversalTrendDynamicStopLossComboConfig
SIZE_METHOD = "_qty"
SLUG = "reversal-trend-dynamic-stop-loss-combo"
LEGACY_NOTIONAL = 1.0
INVALID = [{"max_total_exposure_fraction": 0.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}, {"order_fraction": 1.5}, {"leverage": 0.5}]
STOP_PARAMS = ["stop_loss_pct"]


# --- Strategy Refactor V3 contract -------------------------------------------------
# Requires module globals: PACKAGE, Strategy, CONFIG_CLS, strategy_module, SIZE_METHOD,
# SLUG, LEGACY_NOTIONAL (leverage x order_fraction of the legacy preset), INVALID
# (list of invalid config overrides) and STOP_PARAMS (loss/stop parameter names).

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text(encoding="utf-8"))


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = getattr(Strategy, SIZE_METHOD)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.02)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG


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
    tree = ast.parse((PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CONFIG_CLS(**cfg)


def test_invalid_config_rejected():
    for overrides in INVALID:
        with pytest.raises(ValueError):
            Strategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Strategy(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for stop_param in STOP_PARAMS:
        assert definitions[stop_param]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- Stop / latch / flip behaviour (stubbed engine) ---------------------------------

INSTRUMENT = "TEST-PERP.BINANCE"
PCT = float(_preset()["strategy"]["stop_loss_pct"])
BOUND = ["_apply_direction", "_stop_hit", "_latch_exit", "_is_flat", "on_position_closed"]


def _flow_stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "pending": pending}
    stub = SimpleNamespace(
        id="S-1",
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=PCT),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in BOUND:
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_long_stop_from_actual_average_entry_latches_without_entry():
    stub, calls, _ = _flow_stub(long=True)
    stub._apply_direction(None, 100.0, 100.0 - PCT + 0.01, 100.0)
    assert calls == []
    stub, calls, _ = _flow_stub(long=True)
    stub._apply_direction(-1, 100.0, 100.0 - PCT, 100.0)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None and not _entries(calls)


def test_short_stop_from_actual_average_entry():
    stub, calls, _ = _flow_stub(short=True)
    stub._apply_direction(None, 100.0 + PCT - 0.01, 100.0, 100.0)
    assert calls == []
    stub._apply_direction(1, 100.0 + PCT, 100.0, 100.0)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert not _entries(calls)


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _flow_stub(short=True)
    stub._apply_direction(1, 100.0, 100.0, 100.0)
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0)
    state["positions"], state["short"] = [], False
    stub.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0) and stub._deferred_entry is None


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _flow_stub(long=True)
    stub._apply_direction(-1, 100.0, 100.0, 100.0)
    stub.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))
    assert not _entries(calls)
    stub, calls, state = _flow_stub(long=True)
    stub._apply_direction(-1, 100.0, 100.0, 100.0)
    state["positions"], state["long"], state["pending"] = [], False, True
    stub.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))
    assert not _entries(calls)


def test_restart_rebuilds_stop_from_average_entry():
    stub, calls, _ = _flow_stub(long=True, avg_px_open=200.0)
    stub._apply_direction(None, 200.0, 200.0 * (100.0 - PCT) / 100.0, 190.0)
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True


def test_restart_position_without_strategy_record_is_closed_via_latch():
    stub, calls, _ = _flow_stub(long=True, open_positions=[])
    stub._apply_direction(None, 100.0, 100.0, 100.0)
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True
    stub, calls, _ = _flow_stub(short=True, avg_px_open=0.0)
    stub._apply_direction(None, 100.0, 100.0, 100.0)
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _flow_stub(pending=True)
    stub._exit_pending = True
    stub._apply_direction(1, 100.0, 100.0, 100.0)
    assert stub._exit_pending is True and not _entries(calls)
    state["pending"] = False
    stub._apply_direction(None, 100.0, 100.0, 100.0)
    assert stub._exit_pending is False


def test_flat_signal_closes_reduce_only():
    stub, calls, _ = _flow_stub(long=True)
    stub._apply_direction(0, 100.0, 100.0, 100.0)
    assert calls == [("close", INSTRUMENT, True)]


def test_same_side_signal_does_not_add_exposure_and_flat_enters():
    stub, calls, _ = _flow_stub(long=True)
    stub._apply_direction(1, 100.0, 100.0, 100.0)
    assert calls == []
    stub, calls, _ = _flow_stub()
    stub._apply_direction(-1, 100.0, 100.0, 100.0)
    assert calls == [("enter", OrderSide.SELL, 100.0)]


if __name__ == "__main__":
    unittest.main()
