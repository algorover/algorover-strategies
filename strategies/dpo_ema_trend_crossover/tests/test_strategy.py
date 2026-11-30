from __future__ import annotations

import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

from strategies.dpo_ema_trend_crossover import DpoEmaTrendCrossoverStrategy
from strategies.dpo_ema_trend_crossover import DpoEmaTrendCrossoverStrategyConfig
from strategies.dpo_ema_trend_crossover.strategy import DpoEmaCalculator


class DpoEmaCalculatorTest(unittest.TestCase):
    def test_waits_for_the_full_displaced_sma_window(self) -> None:
        calculator = DpoEmaCalculator(length=4, ema_length=2)

        for close_price in range(1, 7):
            self.assertIsNone(calculator.update(float(close_price)))

        value = calculator.update(7.0)

        self.assertIsNotNone(value)
        assert value is not None
        self.assertEqual(value.dpo, 4.5)
        self.assertEqual(value.ema, 4.5)
        self.assertFalse(value.crossed_above)
        self.assertFalse(value.crossed_below)

    def test_detects_strict_crosses_in_both_directions(self) -> None:
        calculator = DpoEmaCalculator(length=2, ema_length=2)

        values = [
            calculator.update(close_price)
            for close_price in [1.0, 1.0, 1.0, 1.0, 3.0, 0.0]
        ]

        self.assertTrue(values[-2].crossed_above)  # type: ignore[union-attr]
        self.assertFalse(values[-2].crossed_below)  # type: ignore[union-attr]
        self.assertFalse(values[-1].crossed_above)  # type: ignore[union-attr]
        self.assertTrue(values[-1].crossed_below)  # type: ignore[union-attr]

    def test_reset_requires_a_new_full_window(self) -> None:
        calculator = DpoEmaCalculator(length=2, ema_length=2)
        for close_price in [1.0, 2.0, 3.0, 4.0]:
            calculator.update(close_price)

        calculator.reset()

        self.assertIsNone(calculator.update(10.0))
        self.assertIsNone(calculator.update(11.0))
        self.assertIsNone(calculator.update(12.0))


class PackageContractTest(unittest.TestCase):
    def test_exports_one_concrete_config_and_strategy(self) -> None:
        self.assertTrue(issubclass(DpoEmaTrendCrossoverStrategyConfig, StrategyConfig))
        self.assertTrue(issubclass(DpoEmaTrendCrossoverStrategy, Strategy))



# --- Strategy Refactor V3 contract (shared G07 block) ------------------------------

import ast as _ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import SimpleNamespace as _NS  # noqa: E402
from unittest.mock import patch as _patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from strategies.dpo_ema_trend_crossover import strategy as _strategy_module  # noqa: E402

_PKG = _Path(__file__).resolve().parents[1]
_STRATEGY = _strategy_module.DpoEmaTrendCrossoverStrategy
_CONFIG = _strategy_module.DpoEmaTrendCrossoverStrategyConfig
_SIZING = "_quantity"
_SLUG = "dpo-ema-trend-crossover"


def _preset() -> dict:
    return _json.loads((_PKG / "configs/default.json").read_text())


def _manifest() -> dict:
    return _json.loads((_PKG / "marketplace.json").read_text())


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
    with _patch.object(_strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = getattr(_STRATEGY, _SIZING)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=10.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=10.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG == _manifest()["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    if kind == "position":
        kwargs = {"gross": cfg.initial_capital * cfg.max_equivalent_leverage}
    elif kind == "reservation":
        kwargs = {"reserved": cfg.initial_capital * cfg.max_equivalent_leverage}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((_PKG / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return _CONFIG(**cfg)


@pytest.mark.parametrize("overrides", [{"max_total_exposure_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _STRATEGY(_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _STRATEGY(_config())
    c = strategy.config
    manifest = _manifest()
    profile = manifest["execution_profile"]
    venues = [*preset["backtest"]["venues"].values(),
              *[v for variant in preset["backtest"].get("venue_variants", {}).values()
                for v in variant["venues"].values()]]
    for venue in venues:
        assert c.initial_capital == venue["starting_balance"]
        assert c.leverage == venue["default_leverage"]
    assert c.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= c.leverage
    assert c.max_equivalent_leverage >= c.leverage * c.order_fraction
    assert c.initial_capital * c.leverage * c.order_fraction == pytest.approx(9500.0)
    assert c.order_fraction <= c.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    assert {d["value_type"] for d in definitions.values()} <= {"number", "integer", "boolean", "string"}
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name, definition in definitions.items():
        if "stop" in name and definition["value_type"] == "number":
            bounds = definition.get("constraints", {})
            assert bounds.get("minimum", 0) > 0 or bounds.get("exclusive_minimum", -1) >= 0, name
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds



from types import MethodType as _MethodType  # noqa: E402

_IID = "SOLUSDT-PERP.BINANCE"
_BAR = _BarType.from_str("SOLUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
_ENTER = _NS(crossed_above=True, crossed_below=False)
_EXIT = _NS(crossed_above=False, crossed_below=True)


def _bar_stub(*, long=False, pending=False, signal=None, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if long else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = _NS(
        id="S-1", instrument=object(),
        config=_NS(instrument_id=_IID, bar_type=_BAR, stop_loss_pct=10.0),
        portfolio=_NS(is_net_long=lambda i: long, is_net_short=lambda i: False),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False,
        calculator=_NS(update=lambda close: signal),
        _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter_long=lambda price: calls.append(("enter", price)),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, _MethodType(getattr(_STRATEGY, name), stub))
    return stub, calls


def _market_bar(high, low, close):
    return _NS(bar_type=_BAR, high=_NS(as_double=lambda: high), low=_NS(as_double=lambda: low),
               close=_NS(as_double=lambda: close))


def test_v3_signal_entry_and_exit_paths_preserved():
    stub, calls = _bar_stub(signal=_ENTER)
    _STRATEGY.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", 100.0)]
    stub, calls = _bar_stub(long=True, signal=_EXIT)
    _STRATEGY.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", _IID, True)]
    stub, calls = _bar_stub(long=True, signal=_ENTER)
    _STRATEGY.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def test_v3_stop_loss_cancels_and_closes_reduce_only_without_entry():
    stub, calls = _bar_stub(long=True, signal=_ENTER)
    _STRATEGY.on_bar(stub, _market_bar(101.0, 90.01, 95.0))
    assert calls == []
    _STRATEGY.on_bar(stub, _market_bar(101.0, 90.0, 95.0))
    assert calls == [("cancel", _IID), ("close", _IID, True)]
    assert stub._exit_pending is True


def test_v3_net_position_without_strategy_record_is_closed():
    stub, calls = _bar_stub(long=True, open_positions=[])
    _STRATEGY.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", _IID, True) in calls


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls = _bar_stub(pending=True, signal=_ENTER)
    stub._exit_pending = True
    _STRATEGY.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    setattr(stub, "_has_pending_orders", lambda: False)
    _STRATEGY.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 100.0)


if __name__ == "__main__":
    unittest.main()
