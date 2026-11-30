from __future__ import annotations

import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from strategies.kase_dynamic_stop_loss import strategy as strategy_module

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.kase_dynamic_stop_loss.strategy import KaseDynamicStopLoss
from strategies.kase_dynamic_stop_loss.strategy import KaseDynamicStopLossConfig
from strategies.kase_dynamic_stop_loss.strategy import KaseSignalState
from strategies.kase_dynamic_stop_loss.strategy import population_std
from strategies.kase_dynamic_stop_loss.strategy import position_signal
from strategies.kase_dynamic_stop_loss.strategy import weighted_mean


class KaseDynamicStopLossTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = KaseDynamicStopLossConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            length=30,
            level=4,
            reverse=False,
            warmup_days=120,
        )
        strategy = KaseDynamicStopLoss(config)
        self.assertEqual(int(strategy.config.length), 30)
        self.assertEqual(int(strategy.config.level), 4)
        self.assertFalse(strategy.config.reverse)

    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = preset["strategy"]
        config = KaseDynamicStopLossConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            length=strategy_data["length"],
            level=strategy_data["level"],
            reverse=strategy_data["reverse"],
            warmup_days=strategy_data["warmup_days"],
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(int(config.warmup_days), int(config.length) + 20)

    def test_pine_numeric_helpers(self) -> None:
        self.assertAlmostEqual(weighted_mean((1.0, 2.0, 3.0)), 14.0 / 6.0)
        self.assertAlmostEqual(population_std((1.0, 2.0, 3.0)), (2.0 / 3.0) ** 0.5)

    def test_position_direction_and_reverse(self) -> None:
        self.assertEqual(position_signal(close=99.0, res_price=100.0, reverse=False), -1)
        self.assertEqual(position_signal(close=100.0, res_price=100.0, reverse=False), 1)
        self.assertEqual(position_signal(close=99.0, res_price=100.0, reverse=True), 1)

    def test_signal_state_waits_for_all_rolling_series(self) -> None:
        state = KaseSignalState(length=30, level=4, reverse=False)
        signals = []
        for index in range(60):
            center = 100.0 + index
            signals.append(
                state.update(
                    high=center + 2.0,
                    low=center - 1.0,
                    close=center + 1.0,
                    atr=3.0,
                )
            )
        self.assertTrue(all(signal is None for signal in signals[:39]))
        self.assertIn(signals[-1], (-1, 1))

    def test_invalid_source_parameters_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "length"):
            KaseSignalState(length=1, level=4, reverse=False)
        with self.assertRaisesRegex(ValueError, "level"):
            KaseSignalState(length=30, level=5, reverse=False)

PACKAGE = Path(__file__).resolve().parents[1]
CLASS = KaseDynamicStopLoss
CONFIG = KaseDynamicStopLossConfig
SIZER_NAME = "_qty"
SLUG = "kase-dynamic-stop-loss"
OLD_FRACTION = 0.0186
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
BAR = "ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"


def _prime(stub, signal) -> None:
    value = {None: None, OrderSide.BUY: 1, OrderSide.SELL: -1}[signal]
    stub._update_signal = lambda bar: value


def test_fixed_unit_mapping_uses_recorded_median_price():
    cfg = _preset()["strategy"]
    assert cfg["order_fraction"] == pytest.approx(1.0 * 1860.175 / 100000.0, abs=1e-4)


# --- Strategy Refactor V3 contract -------------------------------------------------


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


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
        result = getattr(CLASS, SIZER_NAME)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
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
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue", "notional_fraction"}


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    config = CONFIG.parse(json.dumps(preset["strategy"]))
    strategy = CLASS(config)
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["required_leverage"] == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(OLD_FRACTION)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _bar_stub(*, long=False, short=False, pending=False, signal=None,
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    cfg = {**_preset()["strategy"], "stop_loss_pct": 10.0}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(**cfg),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short,
                                  is_flat=lambda i: not (long or short)),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side)),
    )
    stub.config.instrument_id = INSTRUMENT
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(CLASS, name), stub))
    _prime(stub, signal)
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=_px(high), low=_px(low), close=_px(close),
                           open=_px(close), volume=_px(1000.0), ts_event=0, ts_init=0)


def _px(value):
    return SimpleNamespace(as_double=lambda: value)


def _closed(stub):
    CLASS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signal=OrderSide.BUY)
    CLASS.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    assert calls == [("close", True)]
    assert stub._deferred_entry[0] == OrderSide.BUY
    state["positions"] = []
    _closed(stub)
    assert calls[-1] == ("enter", OrderSide.BUY)
    assert stub._deferred_entry is None


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(short=True, signal=OrderSide.BUY)
    CLASS.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    _closed(stub)  # a position record is still open
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(short=True, signal=OrderSide.BUY)
    CLASS.on_bar(stub2, _market_bar(102.0, 98.0, 101.0))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    _closed(stub2)
    assert not [c for c in calls2 if c[0] == "enter"]


def test_long_stop_cancels_and_closes_reduce_only_without_flip():
    stub, calls, _ = _bar_stub(long=True, signal=OrderSide.SELL, avg_px_open=100.0)
    CLASS.on_bar(stub, _market_bar(101.0, 90.0, 90.5))
    assert calls == [("cancel",), ("close", True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    CLASS.on_bar(stub, _market_bar(109.9, 99.0, 105.0))
    assert calls == []
    CLASS.on_bar(stub, _market_bar(110.0, 99.0, 105.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed_through_latch():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signal=OrderSide.BUY)
    stub._exit_pending = True
    CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False


def test_same_side_signal_does_not_add():
    stub, calls, _ = _bar_stub(long=True, signal=OrderSide.BUY)
    CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def test_flat_signal_enters_through_sizing_path():
    stub, calls, _ = _bar_stub(signal=OrderSide.SELL)
    CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.SELL)]


def _config(**overrides):
    return CONFIG.parse(json.dumps({**_preset()["strategy"], **overrides}))


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.9, "max_total_exposure_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLASS(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
