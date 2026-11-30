"""Public contracts for the Ehlers DSMA trend strategy."""

from __future__ import annotations

import math
import json
from pathlib import Path
import unittest
import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ehlers_dsma_trend import strategy as strategy_module

from strategies.ehlers_dsma_trend.strategy import (
    DeviationScaledMovingAverage,
    EhlersDsmaTrend,
    EhlersDsmaTrendConfig,
    dsma_cross_direction,
    position_actions,
    validate_parameters,
)


class EhlersDsmaTrendTests(unittest.TestCase):
    def test_constant_price_stays_finite_and_unchanged(self) -> None:
        state = DeviationScaledMovingAverage(10)
        values = [state.update(100.0) for _ in range(20)]
        self.assertTrue(all(math.isfinite(value) for value in values))
        self.assertAlmostEqual(values[-1], 100.0)

    def test_large_deviation_clamps_alpha_and_tracks_price_without_overshoot(self) -> None:
        state = DeviationScaledMovingAverage(10)
        state.update(100.0)
        state.update(100.0)
        self.assertEqual(state.update(110.0), 110.0)
        self.assertEqual(state.update(110.0), 110.0)

    def test_state_rejects_invalid_period_and_non_finite_price(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least 4"):
            DeviationScaledMovingAverage(3)
        with self.assertRaisesRegex(ValueError, "finite"):
            DeviationScaledMovingAverage(10).update(math.nan)

    def test_parameters_require_ordered_periods_and_bounded_notional(self) -> None:
        validate_parameters(4, 8, 0.6)
        for arguments in ((3, 8, 0.6), (8, 8, 0.6), (8, 4, 0.6)):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                validate_parameters(*arguments)
        for fraction in (0.0, 1.01, math.inf):
            with self.subTest(fraction=fraction), self.assertRaisesRegex(
                ValueError,
                "order_fraction",
            ):
                validate_parameters(4, 8, fraction)

    def test_cross_direction_uses_completed_previous_pair(self) -> None:
        self.assertEqual(dsma_cross_direction(99.0, 100.0, 101.0, 100.0), "LONG")
        self.assertEqual(dsma_cross_direction(101.0, 100.0, 99.0, 100.0), "SHORT")
        self.assertIsNone(dsma_cross_direction(99.0, 100.0, 99.5, 100.0))

    def test_opposite_signal_closes_and_targets_reverse_side(self) -> None:
        self.assertEqual(position_actions("SHORT", True, False), (True, "SHORT"))
        self.assertEqual(position_actions("LONG", False, True), (True, "LONG"))
        self.assertEqual(position_actions("LONG", False, False), (False, "LONG"))
        self.assertEqual(position_actions(None, True, False), (False, None))

    def test_strategy_exports_native_config_and_adapter(self) -> None:
        self.assertEqual(EhlersDsmaTrendConfig.__name__, "EhlersDsmaTrendConfig")
        self.assertEqual(EhlersDsmaTrend.__name__, "EhlersDsmaTrend")

    def test_default_preset_locks_native_contract(self) -> None:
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
        self.assertEqual(strategy["fast_period"], 40)
        self.assertEqual(strategy["slow_period"], 100)
        self.assertEqual(strategy["order_fraction"], 0.5)
        self.assertEqual(strategy["initial_capital"], 10_000)
        venue = preset["backtest"]["venues"]["BINANCE"]
        self.assertEqual(venue["starting_balance"], 10_000)
        self.assertEqual(venue["default_leverage"], 1.0)
        self.assertEqual(venue["maker_fee_bps"], 7.0)
        self.assertEqual(venue["taker_fee_bps"], 7.0)

    def test_publish_candidate_has_v2_manifest(self) -> None:
        strategy_dir = Path(__file__).parents[1]
        manifest = json.loads(
            (strategy_dir / "marketplace.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["manifest_version"], 2)
        self.assertEqual(manifest["slug"], "ehlers-dsma-trend")
        self.assertIn(manifest["distribution"], {"all", "research"})
        self.assertEqual(set(manifest["translations"]), {"ko", "zh-CN", "zh-TW"})
        for translation in manifest["translations"].values():
            self.assertEqual(set(translation), {"name", "summary", "description"})


# --- Strategy Refactor V3 contract -------------------------------------------------

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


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
        result = EhlersDsmaTrend._qty(stub, 100.0)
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
    assert event["strategy_slug"] == json.loads((PACKAGE / "marketplace.json").read_text())["slug"]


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
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _bar_stub(*, long=False, short=False, pending=False, signal=None,
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, stop_loss_pct=8.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _advance=lambda bar, trade: signal,
        _pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(EhlersDsmaTrend, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signal="LONG")
    EhlersDsmaTrend.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0)
    state["positions"] = []
    EhlersDsmaTrend.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)
    assert stub._deferred_entry is None


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(short=True, signal="LONG")
    EhlersDsmaTrend.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    EhlersDsmaTrend.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(short=True, signal="LONG")
    EhlersDsmaTrend.on_bar(stub2, _market_bar(102.0, 98.0, 101.0))
    state2["positions"] = []
    stub2._pending = lambda: True
    EhlersDsmaTrend.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_long_stop_loss_cancels_and_closes_reduce_only_without_flip():
    low = 100.0 * (100.0 - 8.0) / 100.0
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    EhlersDsmaTrend.on_bar(stub, _market_bar(101.0, low + 0.01, 100.5))
    assert calls == []
    stub._advance = lambda bar, trade: "SHORT"
    EhlersDsmaTrend.on_bar(stub, _market_bar(101.0, low, 100.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_stop_uses_actual_average_entry():
    high = 100.0 * (100.0 + 8.0) / 100.0
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    EhlersDsmaTrend.on_bar(stub, _market_bar(high - 0.01, 99.0, 100.0))
    assert calls == []
    EhlersDsmaTrend.on_bar(stub, _market_bar(high, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    EhlersDsmaTrend.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signal="LONG")
    stub._exit_pending = True
    EhlersDsmaTrend.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._pending = lambda: False
    EhlersDsmaTrend.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_same_side_signal_does_not_add():
    stub, calls, _ = _bar_stub(long=True, signal="LONG")
    EhlersDsmaTrend.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return EhlersDsmaTrendConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        EhlersDsmaTrend(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = EhlersDsmaTrend(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.5)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


if __name__ == "__main__":
    unittest.main()
