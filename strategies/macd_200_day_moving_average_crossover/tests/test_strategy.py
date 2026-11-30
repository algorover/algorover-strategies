from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy
from strategies import macd_200_day_moving_average_crossover as strategy_package
from strategies.macd_200_day_moving_average_crossover.strategy import Macd200DayMovingAverageCrossoverConfig
from strategies.macd_200_day_moving_average_crossover.strategy import _RollingSma
from strategies.macd_200_day_moving_average_crossover.strategy import fmz_signal


class SignalRulesTest(unittest.TestCase):
    def test_long_rule_requires_negative_bullish_macd_above_average(self) -> None:
        self.assertEqual(fmz_signal(101.0, 100.0, -1.0, -2.0, "FLAT"), "ENTER_LONG")
        self.assertIsNone(fmz_signal(101.0, 100.0, 1.0, 0.0, "FLAT"))
        self.assertIsNone(fmz_signal(99.0, 100.0, -1.0, -2.0, "FLAT"))

    def test_short_rule_requires_positive_bearish_macd_below_average(self) -> None:
        self.assertEqual(fmz_signal(99.0, 100.0, 1.0, 2.0, "FLAT"), "ENTER_SHORT")
        self.assertIsNone(fmz_signal(99.0, 100.0, -1.0, 0.0, "FLAT"))
        self.assertIsNone(fmz_signal(101.0, 100.0, 1.0, 2.0, "FLAT"))

    def test_rules_reverse_but_do_not_repeat_the_current_direction(self) -> None:
        self.assertEqual(fmz_signal(101.0, 100.0, -1.0, -2.0, "SHORT"), "ENTER_LONG")
        self.assertEqual(fmz_signal(99.0, 100.0, 1.0, 2.0, "LONG"), "ENTER_SHORT")
        self.assertIsNone(fmz_signal(101.0, 100.0, -1.0, -2.0, "LONG"))
        self.assertIsNone(fmz_signal(99.0, 100.0, 1.0, 2.0, "SHORT"))

    def test_rolling_sma_waits_for_the_full_window(self) -> None:
        average = _RollingSma(3)
        average.update_raw(1.0)
        average.update_raw(2.0)
        self.assertFalse(average.initialized)
        average.update_raw(3.0)
        self.assertTrue(average.initialized)
        self.assertEqual(average.value, 2.0)
        average.update_raw(6.0)
        self.assertEqual(average.value, 11.0 / 3.0)


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = Macd200DayMovingAverageCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            fast_length=12,
            slow_length=26,
            signal_length=9,
            sma_source=False,
            sma_signal=False,
            moving_average_length=200,
            warmup_days=1,
        )
        self.assertEqual(
            (config.fast_length, config.slow_length, config.signal_length),
            (12, 26, 9),
        )
        self.assertEqual(config.moving_average_length, 200)
        self.assertFalse(config.sma_source)
        self.assertFalse(config.sma_signal)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = Macd200DayMovingAverageCrossoverConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_length, config.slow_length)
        required_bars = max(
            config.moving_average_length,
            config.slow_length + config.signal_length,
        )
        self.assertGreaterEqual(config.warmup_days * 1440, required_bars)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "macd_200_day_moving_average_crossover",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(descriptor.strategy_cls.__name__, "Macd200DayMovingAverageCrossover")
        self.assertEqual(
            descriptor.config_cls.__name__,
            "Macd200DayMovingAverageCrossoverConfig",
        )

    def test_package_exports_exactly_one_concrete_strategy_and_config(self) -> None:
        exported = [getattr(strategy_package, name) for name in strategy_package.__all__]
        strategy_types = [item for item in exported if isinstance(item, type) and issubclass(item, Strategy)]
        config_types = [
            item
            for item in exported
            if isinstance(item, type) and issubclass(item, Macd200DayMovingAverageCrossoverConfig)
        ]
        self.assertEqual(len(strategy_types), 1)
        self.assertEqual(len(config_types), 1)
        self.assertEqual(
            strategy_package.__all__,
            ["Macd200DayMovingAverageCrossover", "Macd200DayMovingAverageCrossoverConfig"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "macd-200-day-moving-average-crossover")
        self.assertTrue(payload["version"])


if __name__ == "__main__":
    unittest.main()


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest as _pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide as _Side
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.macd_200_day_moving_average_crossover import strategy as _module

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.Macd200DayMovingAverageCrossover
_CFG = _module.Macd200DayMovingAverageCrossoverConfig
_SLUG = "macd-200-day-moving-average-crossover"
_LEGACY_NOTIONAL = 0.0061133
_INSTRUMENT = "ETHUSDT-PERP.BINANCE"


def _preset(name: str = "default") -> dict:
    return _json.loads((_PACKAGE / f"configs/{name}.json").read_text())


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


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, **kwargs):
    snapshot = _NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _CLS._qty(stub, 100.0, **kwargs)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0, max_total_exposure_fraction=1.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0, max_total_exposure_fraction=1.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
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
    assert strategy.config.leverage == profile["default_leverage"]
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
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


_BAR_TYPE = _BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _market_bar(high, low, close):
    return _NS(bar_type=_BAR_TYPE, high=_NS(as_double=lambda: high), low=_NS(as_double=lambda: low),
               close=_NS(as_double=lambda: close), open=_NS(as_double=lambda: close))


_PCT = _preset()["strategy"].get("stop_loss_pct", 10.0)
_QUIET = (100.0 + _PCT / 4, 100.0 - _PCT / 4, 100.0 + _PCT / 8)


def _flip_stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "pending": pending}
    stub = _NS(
        id="S-1", instrument=object(),
        config=_NS(**{**_preset()["strategy"], "instrument_id": _INSTRUMENT}),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    return stub, calls, state


def test_v3_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _flip_stub(short=True)
    _CLS._trade(stub, _market_bar(*_QUIET), True, False)
    assert calls == [("close", _INSTRUMENT, True)]
    assert stub._deferred_entry == (_Side.BUY, _QUIET[2])
    state["positions"] = []
    _CLS.on_position_closed(stub, _NS(instrument_id=_INSTRUMENT))
    assert calls[-1] == ("enter", _Side.BUY, _QUIET[2])
    assert stub._deferred_entry is None


def test_v3_reversal_does_not_open_while_opposite_side_open_or_pending():
    stub, calls, _ = _flip_stub(short=True)
    _CLS._trade(stub, _market_bar(*_QUIET), True, False)
    _CLS.on_position_closed(stub, _NS(instrument_id=_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _flip_stub(short=True)
    _CLS._trade(stub2, _market_bar(*_QUIET), True, False)
    state2["positions"] = []
    state2["pending"] = True
    _CLS.on_position_closed(stub2, _NS(instrument_id=_INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_v3_long_stop_cancels_and_closes_reduce_only_and_latches():
    pct = _preset()["strategy"]["stop_loss_pct"]
    stub, calls, _ = _flip_stub(long=True, avg_px_open=100.0)
    _CLS._trade(stub, _market_bar(101.0, 100.0 - pct + 0.01, 100.0), False, False)
    assert calls == []
    _CLS._trade(stub, _market_bar(101.0, 100.0 - pct, 100.0 - pct), False, True)
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_v3_short_stop_uses_actual_average_entry():
    pct = _preset()["strategy"]["stop_loss_pct"]
    stub, calls, _ = _flip_stub(short=True, avg_px_open=100.0)
    _CLS._trade(stub, _market_bar(100.0 + pct - 0.01, 99.0, 100.0), False, False)
    assert calls == []
    _CLS._trade(stub, _market_bar(100.0 + pct, 99.0, 100.0), False, False)
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]


def test_v3_restart_position_stop_rebuilt_from_avg_px_open_or_closed():
    # Fresh instance state (no in-memory entry): the stop derives from avg_px_open.
    pct = _preset()["strategy"]["stop_loss_pct"]
    stub, calls, _ = _flip_stub(long=True, avg_px_open=200.0)
    _CLS._trade(stub, _market_bar(201.0, 200.0 * (1 - pct / 100.0), 199.0), False, False)
    assert ("close", _INSTRUMENT, True) in calls
    # A net position without a strategy position record is closed via the latch.
    stub2, calls2, _ = _flip_stub(long=True, open_positions=[])
    _CLS._trade(stub2, _market_bar(101.0, 99.0, 100.0), False, False)
    assert ("close", _INSTRUMENT, True) in calls2 and stub2._exit_pending is True


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _flip_stub(pending=True)
    stub._exit_pending = True
    _CLS._trade(stub, _market_bar(101.0, 99.0, 100.0), True, False)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _CLS._trade(stub, _market_bar(101.0, 99.0, 100.0), True, False)
    assert stub._exit_pending is False and calls[-1] == ("enter", _Side.BUY, 100.0)


def test_v3_same_side_signal_does_not_add():
    stub, calls, _ = _flip_stub(long=True)
    _CLS._trade(stub, _market_bar(*_QUIET), True, False)
    assert calls == []


@_pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.99, "max_total_exposure_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _CLS(_config(**overrides))
