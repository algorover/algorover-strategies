from __future__ import annotations

import json
from pathlib import Path
import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ema_golden_cross_pullback_strategy.strategy import crossed_above
from strategies.ema_golden_cross_pullback_strategy.strategy import crossed_below
from strategies.ema_golden_cross_pullback_strategy.strategy import EmaGoldenCrossPullbackStrategy
from strategies.ema_golden_cross_pullback_strategy.strategy import EmaGoldenCrossPullbackStrategyConfig
from strategies.ema_golden_cross_pullback_strategy.strategy import exit_levels
from strategies.ema_golden_cross_pullback_strategy.strategy import position_fraction


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def make_config(**overrides) -> EmaGoldenCrossPullbackStrategyConfig:
    """Build a configuration with the source market defaults."""
    values = {"instrument_id": INSTRUMENT, "bar_type": BAR_TYPE}
    values.update(overrides)
    return EmaGoldenCrossPullbackStrategyConfig(**values)


class EmaGoldenCrossPullbackStrategyTests(unittest.TestCase):
    def test_crosses_use_current_and_previous_ema_values(self) -> None:
        self.assertTrue(crossed_above(99.0, 100.0, 101.0, 100.5))
        self.assertFalse(crossed_above(101.0, 100.0, 102.0, 101.0))
        self.assertTrue(crossed_below(101.0, 100.0, 99.0, 99.5))
        self.assertFalse(crossed_below(99.0, 100.0, 98.0, 99.0))

    def test_position_fraction_matches_fmz_risk_cap(self) -> None:
        self.assertEqual(position_fraction(0.01, 0.02), 1.0)
        self.assertAlmostEqual(position_fraction(0.04, 0.02), 0.5)

    def test_exit_levels_preserve_direction_and_reward_ratio(self) -> None:
        self.assertEqual(exit_levels(100.0, 0.01, 2.06, is_long=True), (99.0, 102.06))
        self.assertEqual(exit_levels(100.0, 0.01, 2.06, is_long=False), (101.0, 97.94))

    def test_pullback_extrema_reset_on_opposing_crosses(self) -> None:
        strategy = EmaGoldenCrossPullbackStrategy(make_config())
        strategy._update_pullback_extrema(101.0, 103.0, 100.0, cross_up=True, cross_down=False)
        strategy._update_pullback_extrema(102.0, 104.0, 99.0, cross_up=False, cross_down=False)
        self.assertEqual(strategy._above_max_close, 102.0)
        self.assertEqual(strategy._above_max_high, 104.0)
        strategy._update_pullback_extrema(98.0, 100.0, 97.0, cross_up=False, cross_down=True)
        strategy._update_pullback_extrema(99.0, 101.0, 96.0, cross_up=False, cross_down=False)
        self.assertEqual(strategy._below_min_close, 98.0)
        self.assertEqual(strategy._below_min_low, 96.0)

    def test_invalid_risk_limits_and_warmup_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "risk_limit_low"):
            EmaGoldenCrossPullbackStrategy(make_config(risk_limit_low=0.02, risk_limit_high=0.02))
        with self.assertRaisesRegex(ValueError, "warmup_days"):
            EmaGoldenCrossPullbackStrategy(make_config(warmup_days=15))

    def test_default_preset_keeps_signal_parameters_and_loads(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        preset = json.loads((package_dir / "configs" / "default.json").read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        self.assertEqual(strategy["target_stop_ratio"], 3.0)
        self.assertEqual(strategy["risk_limit_low"], 0.008)
        self.assertEqual(strategy["risk_limit_high"], 0.02)
        self.assertFalse(preset["backtest"]["download"])


# --- Strategy Refactor V3 contract -------------------------------------------------
import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.ema_golden_cross_pullback_strategy import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
V3_INSTRUMENT = "ETHUSDT-PERP.BINANCE"
BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
CLS = EmaGoldenCrossPullbackStrategy


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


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
        result = CLS._position_quantity(stub, 100.0)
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
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _manifest()["slug"]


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


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return EmaGoldenCrossPullbackStrategyConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = _manifest()
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def test_risk_cap_multiplier_scales_order_and_stays_inside_cap(capsys):
    stub = _sizing_stub()
    snapshot = SimpleNamespace(current_equity=stub.config.initial_capital,
                               current_gross_exposure=0.0, reserved_open_order_exposure=0.0)
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot):
        half = CLS._position_quantity(stub, 100.0, 0.5)
    event = _event(capsys)
    expected = stub.config.initial_capital * stub.config.order_fraction * 0.5 / 200.0
    assert float(half) == pytest.approx(expected, abs=0.01)
    assert event["context"]["strategy_size_multiplier"] == 0.5
    assert strategy_module.position_fraction(0.04, 0.02) == pytest.approx(0.5)
    assert 0.0 < strategy_module.position_fraction(0.009, 0.02) <= 1.0


def _bar_stub(*, long=False, short=False, pending=False, avg_px_open=100.0,
              open_positions=None, entry_risk=0.01):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), _start_ns=0,
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, target_stop_ratio=3.0,
                               risk_limit_low=0.008, risk_limit_high=0.02),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _entry_risk=entry_risk,
        _previous_close=None, _previous_pullback_ema=None,
        pullback_ema=SimpleNamespace(update_raw=lambda v: None, value=100.0, initialized=False),
        pullback_limit_ema=SimpleNamespace(update_raw=lambda v: None, value=100.0,
                                           initialized=False),
        trend_ema=SimpleNamespace(update_raw=lambda v: None, value=100.0, initialized=False),
        _update_pullback_extrema=lambda *a, **k: None,
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price, risk: calls.append(("enter", side, price)),
    )
    for name in ("_exit_touched", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, ts_event=1,
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_swing_stop_from_actual_fill_cancels_and_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0, entry_risk=0.01)
    CLS._process_bar(stub, _market_bar(101.0, 99.1, 100.0), allow_trading=True)
    assert calls == []
    CLS._process_bar(stub, _market_bar(101.0, 99.0, 100.0), allow_trading=True)
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_target_touch_closes_short_reduce_only():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0, entry_risk=0.01)
    CLS._process_bar(stub, _market_bar(100.5, 97.0, 98.0), allow_trading=True)
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_restart_without_entry_risk_or_position_record_closes_position():
    stub, calls, _ = _bar_stub(long=True, entry_risk=None)
    CLS._process_bar(stub, _market_bar(100.5, 99.9, 100.0), allow_trading=True)
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    stub2, calls2, _ = _bar_stub(short=True, open_positions=[])
    CLS._process_bar(stub2, _market_bar(100.5, 99.9, 100.0), allow_trading=True)
    assert ("close", V3_INSTRUMENT, True) in calls2


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True)
    stub._exit_pending = True
    CLS._process_bar(stub, _market_bar(101.0, 99.0, 100.0), allow_trading=True)
    assert stub._exit_pending is True and calls == [("cancel", V3_INSTRUMENT)]
    state["pending"] = False
    CLS._process_bar(stub, _market_bar(101.0, 99.0, 100.0), allow_trading=True)
    assert stub._exit_pending is False and stub._entry_risk is None


def test_historical_bars_never_trade():
    stub, calls, _ = _bar_stub(long=True, entry_risk=None)
    CLS._process_bar(stub, _market_bar(101.0, 50.0, 100.0), allow_trading=False)
    assert calls == []


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 1.0, "max_total_exposure_fraction": 0.9},
    {"max_total_exposure_fraction": 1.2},
    {"risk_limit_low": 0.0005},
    {"risk_limit_high": 1.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))
