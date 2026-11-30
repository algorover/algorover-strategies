from __future__ import annotations

import inspect
import json
from pathlib import Path
import unittest

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

import strategies.ema_bollinger_bands_breakout_strategy as package
from strategies.ema_bollinger_bands_breakout_strategy.strategy import EmaBollingerBandsBreakoutStrategy
from strategies.ema_bollinger_bands_breakout_strategy.strategy import EmaBollingerBandsBreakoutStrategyConfig


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class EmaBollingerBandsBreakoutStrategyTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        concrete_configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.ema_bollinger_bands_breakout_strategy")
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.ema_bollinger_bands_breakout_strategy")
            and issubclass(value, Strategy)
            and value is not Strategy
        ]

        self.assertEqual(concrete_configs, [EmaBollingerBandsBreakoutStrategyConfig])
        self.assertEqual(concrete_strategies, [EmaBollingerBandsBreakoutStrategy])

    def test_discovery_and_defaults_match_the_source(self) -> None:
        descriptor = resolve_strategy(
            "ema_bollinger_bands_breakout_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(EmaBollingerBandsBreakoutStrategyConfig, payload["strategy"])

        self.assertIs(descriptor.strategy_cls, EmaBollingerBandsBreakoutStrategy)
        self.assertIs(descriptor.config_cls, EmaBollingerBandsBreakoutStrategyConfig)
        self.assertEqual(config.ema_length, 5)
        self.assertEqual(config.bb_length, 20)
        self.assertEqual(config.bb_multiplier, 2.0)
        self.assertEqual(config.target_points, 1000.0)
        self.assertEqual(config.order_fraction, 0.639393)
        self.assertEqual(config.warmup_days, 2)
        self.assertTrue(str(config.bar_type).endswith("1-HOUR-LAST-EXTERNAL"))

    def test_trigger_is_replaced_and_can_confirm_either_direction(self) -> None:
        result = EmaBollingerBandsBreakoutStrategy._flat_bar_result(
            high=113.0,
            low=111.0,
            close=112.0,
            ema=100.0,
            upper=110.0,
            lower=90.0,
            trigger_high=None,
            trigger_low=None,
            trigger_close=None,
        )
        self.assertEqual(result, (113.0, 111.0, 112.0, 0))

        short_result = EmaBollingerBandsBreakoutStrategy._flat_bar_result(
            high=112.0,
            low=110.0,
            close=111.0,
            ema=100.0,
            upper=114.0,
            lower=90.0,
            trigger_high=result[0],
            trigger_low=result[1],
            trigger_close=result[2],
        )
        self.assertEqual(short_result, (None, None, None, -1))

        long_result = EmaBollingerBandsBreakoutStrategy._flat_bar_result(
            high=114.0,
            low=112.0,
            close=113.0,
            ema=100.0,
            upper=115.0,
            lower=90.0,
            trigger_high=result[0],
            trigger_low=result[1],
            trigger_close=result[2],
        )
        self.assertEqual(long_result, (None, None, None, 1))

    def test_strict_confirmations_do_not_accept_equal_prices(self) -> None:
        common = {
            "ema": 100.0,
            "upper": 120.0,
            "lower": 80.0,
            "trigger_high": 110.0,
            "trigger_low": 90.0,
            "trigger_close": 100.0,
        }
        self.assertEqual(
            EmaBollingerBandsBreakoutStrategy._flat_bar_result(
                high=110.0,
                low=90.0,
                close=100.0,
                **common,
            )[-1],
            0,
        )

    def test_exit_checks_stop_before_target(self) -> None:
        reason = EmaBollingerBandsBreakoutStrategy._exit_reason(
            is_long=True,
            high=1200.0,
            low=90.0,
            stop_loss=95.0,
            target_price=1100.0,
        )
        self.assertEqual(reason, "stop")
        self.assertEqual(
            EmaBollingerBandsBreakoutStrategy._exit_reason(
                is_long=False,
                high=105.0,
                low=-900.0,
                stop_loss=110.0,
                target_price=-800.0,
            ),
            "target",
        )

    def test_marketplace_has_version(self) -> None:
        marketplace = json.loads((PACKAGE_ROOT / "marketplace.json").read_text(encoding="utf-8"))
        self.assertTrue(marketplace["version"])

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            self.assertTrue(source.read_text(encoding="utf-8").isascii(), source)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest as _pytest

from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide as _OrderSide
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.ema_bollinger_bands_breakout_strategy import strategy as _module
from strategies.ema_bollinger_bands_breakout_strategy.strategy import EmaBollingerBandsBreakoutStrategy as _Strategy
from strategies.ema_bollinger_bands_breakout_strategy.strategy import (
    EmaBollingerBandsBreakoutStrategyConfig as _Config,
)

_PACKAGE = Path(__file__).resolve().parents[1]
_SLUG = "ema-bollinger-bands-breakout-strategy"


def _v3_preset() -> dict:
    return json.loads((_PACKAGE / "configs/default.json").read_text(encoding="utf-8"))


def _sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=0.01,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    capital = cfg["initial_capital"] * 1000.0
    one = _size(_sizing_stub(initial_capital=capital, leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(initial_capital=capital, leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = capital * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == _pytest.approx(expected, abs=0.01)
    assert float(two) == _pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG


@_pytest.mark.parametrize("kind", ["position", "reservation"])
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
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


@_pytest.mark.parametrize("overrides", [{"order_fraction": 0.8}, {"max_total_exposure_fraction": 1.5}])
def test_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _Strategy(_v3_config())
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = json.loads((_PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Fixed 1.0 BTC at the benchmark-window median close 63939.3 / (initial_capital x leverage).
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(
        1.0 * 63939.3 / strategy.config.initial_capital)
    assert manifest["execution_profile"]["shorting_required"] is True
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


_BAR = _BarType.from_str(_v3_preset()["strategy"]["bar_type"])
_INSTRUMENT = _InstrumentId.from_str(_v3_preset()["strategy"]["instrument_id"])


def _market_bar(high, low, close):
    return _NS(bar_type=_BAR, high=_NS(as_double=lambda: high), low=_NS(as_double=lambda: low),
               close=_NS(as_double=lambda: close), ts_event=0)


_OVERRIDDEN = {"_has_pending", "_update_indicators", "_qty", "_submit_market_order"}


def _stub(*, long=False, short=False, pending=False, **state):
    calls = []
    box = {"long": long, "short": short, "pending": pending}
    stub = _NS(
        id="S-1", instrument=object(), config=_v3_config(),
        portfolio=_NS(is_net_long=lambda i: box["long"], is_net_short=lambda i: box["short"]),
        bollinger=_NS(initialized=True, upper=130.0, lower=90.0), _ema=100.0,
        _exit_pending=False, _in_trade=False, _is_long=False, _stop_loss=None, _target_price=None,
        _trigger_high=None, _trigger_low=None, _trigger_close=None,
        _has_pending=lambda: box["pending"],
        _update_indicators=lambda close: None,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_market_order=lambda side, price: calls.append(("enter", side, price)),
    )
    for key, value in state.items():
        setattr(stub, key, value)
    for name, member in vars(_Strategy).items():
        if (name.startswith("_") and not name.startswith("__") and callable(member)
                and name not in _OVERRIDDEN):
            bound = member.__func__ if isinstance(member, staticmethod) else _MethodType(member, stub)
            setattr(stub, name, bound)
    return stub, calls, box


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_exit_latch_closes_reduce_only_until_flat_without_pending():
    stub, calls, box = _stub(long=True)
    assert stub._latch_exit(True) is True
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True
    box["pending"] = True
    assert stub._latch_exit(False) is True and stub._exit_pending is True
    box["pending"] = False
    assert stub._latch_exit(False) is False and stub._exit_pending is False


def test_short_stop_hit_cancels_closes_and_latches():
    stub, calls, _ = _stub(short=True, _in_trade=True, _is_long=False, _stop_loss=105.0,
                           _target_price=80.0)
    _Strategy.on_bar(stub, _market_bar(105.0, 100.0, 101.0))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._in_trade is False and not _entries(calls)


def test_restart_position_without_recorded_trade_is_closed_via_latch():
    stub, calls, _ = _stub(long=True)
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_confirmed_trigger_enters_when_flat_and_not_while_pending():
    trigger = {"_trigger_high": 113.0, "_trigger_low": 111.0, "_trigger_close": 112.0}
    stub, calls, _ = _stub(**trigger)
    _Strategy.on_bar(stub, _market_bar(114.0, 112.0, 113.0))
    assert calls == [("enter", _OrderSide.BUY, 113.0)]
    assert stub._in_trade is True and stub._stop_loss == 111.0 and stub._target_price == 1113.0
    stub2, calls2, _ = _stub(pending=True, **trigger)
    _Strategy.on_bar(stub2, _market_bar(114.0, 112.0, 113.0))
    assert calls2 == []


def test_latched_exit_blocks_entries_until_flat_without_pending():
    trigger = {"_trigger_high": 113.0, "_trigger_low": 111.0, "_trigger_close": 112.0}
    stub, calls, box = _stub(pending=True, **trigger)
    stub._exit_pending = True
    _Strategy.on_bar(stub, _market_bar(114.0, 112.0, 113.0))
    assert stub._exit_pending is True and not _entries(calls)
    box["pending"] = False
    _Strategy.on_bar(stub, _market_bar(114.0, 112.0, 113.0))
    assert stub._exit_pending is False and len(_entries(calls)) == 1


if __name__ == "__main__":
    unittest.main()
