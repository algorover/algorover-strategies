from __future__ import annotations

import json
from pathlib import Path
import unittest

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy
from strategies.ema100_nupl_relative_unrealized_profit import Ema100NuplRelativeUnrealizedProfit
from strategies.ema100_nupl_relative_unrealized_profit import Ema100NuplRelativeUnrealizedProfitConfig
from strategies.ema100_nupl_relative_unrealized_profit.strategy import source_signal_direction
from strategies.ema100_nupl_relative_unrealized_profit.strategy import stop_price
from strategies.ema100_nupl_relative_unrealized_profit.strategy import stop_touched


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class SignalTests(unittest.TestCase):
    def test_positive_placeholder_values_confirm_only_the_long_crossover(self) -> None:
        self.assertEqual(
            source_signal_direction(
                previous_close=99.0,
                previous_ema=100.0,
                close=101.0,
                ema=100.5,
                placeholder_scale=0.0001,
            ),
            1,
        )
        self.assertEqual(
            source_signal_direction(
                previous_close=101.0,
                previous_ema=100.0,
                close=99.0,
                ema=99.5,
                placeholder_scale=0.0001,
            ),
            0,
        )

    def test_cross_requires_previous_close_on_the_other_side(self) -> None:
        self.assertEqual(
            source_signal_direction(
                previous_close=101.0,
                previous_ema=100.0,
                close=102.0,
                ema=100.5,
                placeholder_scale=0.0001,
            ),
            0,
        )

    def test_stop_levels_match_the_source_close_multipliers(self) -> None:
        self.assertAlmostEqual(stop_price(close=100.0, direction=1, stop_loss_fraction=0.1), 90.0)
        self.assertAlmostEqual(stop_price(close=100.0, direction=-1, stop_loss_fraction=0.1), 110.0)

    def test_active_stop_uses_the_matching_bar_extreme(self) -> None:
        self.assertTrue(stop_touched(low=89.0, high=105.0, direction=1, active_stop=90.0))
        self.assertFalse(stop_touched(low=91.0, high=111.0, direction=1, active_stop=90.0))
        self.assertTrue(stop_touched(low=95.0, high=111.0, direction=-1, active_stop=110.0))
        self.assertFalse(stop_touched(low=89.0, high=109.0, direction=-1, active_stop=110.0))


class PackageTests(unittest.TestCase):
    def test_package_exposes_one_strategy_and_config(self) -> None:
        descriptor = resolve_strategy(
            "ema100_nupl_relative_unrealized_profit",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, Ema100NuplRelativeUnrealizedProfit)
        self.assertIs(descriptor.config_cls, Ema100NuplRelativeUnrealizedProfitConfig)
        self.assertTrue(issubclass(descriptor.strategy_cls, Strategy))
        self.assertTrue(issubclass(descriptor.config_cls, StrategyConfig))

    def test_recommended_preset_and_marketplace_contract(self) -> None:
        default_config = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        marketplace = json.loads((PACKAGE_ROOT / "marketplace.json").read_text())
        self.assertEqual(
            default_config["strategy"]["instrument_id"],
            default_config["backtest"]["markets"][0]["instrument_id"],
        )
        self.assertEqual(
            default_config["strategy"]["bar_type"],
            default_config["backtest"]["markets"][0]["bar_type"],
        )
        self.assertEqual(default_config["backtest"]["days"], 90)
        self.assertEqual(marketplace["slug"], "ema100-nupl-relative-unrealized-profit")


# --- Strategy Refactor V3 contract -------------------------------------------------

import json
from pathlib import Path
import ast as _ast
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest as _pytest

from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide as _OrderSide
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.ema100_nupl_relative_unrealized_profit import strategy as _module
from strategies.ema100_nupl_relative_unrealized_profit.strategy import Ema100NuplRelativeUnrealizedProfit as _Strategy
from strategies.ema100_nupl_relative_unrealized_profit.strategy import Ema100NuplRelativeUnrealizedProfitConfig as _Config

_PACKAGE = Path(__file__).resolve().parents[1]
_SLUG = "ema100-nupl-relative-unrealized-profit"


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


@_pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}, {"stop_loss_fraction": 0.0005}, {"stop_loss_fraction": 1.0}])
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
    # Fixed 1.0 ETH at the median ETHUSDT daily close 1860.175 over the benchmark window.
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(1860.175 / 100000.0, abs=1e-4)
    assert "fixed_quantity" not in preset["strategy"]
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert definitions["stop_loss_fraction"]["constraints"]["minimum"] == 0.001
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


_BAR = _BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
_INSTRUMENT = "ETHUSDT-PERP.BINANCE"


def _market_bar(high, low, close):
    return _NS(bar_type=_BAR, high=_NS(as_double=lambda: high), low=_NS(as_double=lambda: low),
               close=_NS(as_double=lambda: close))


def _stop_stub(*, long=False, short=False, avg_px_open=100.0, open_positions=None, pending=False):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending}
    stub = _NS(
        id="S-1", instrument=object(), signal_bar_type=_BAR,
        config=_NS(instrument_id=_INSTRUMENT, bar_type=_BAR, stop_loss_pct=10.0, stop_loss_fraction=0.1, placeholder_scale=0.0001),
        portfolio=_NS(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None, _direction=1 if long else (-1 if short else 0),
        _active_stop=None, ema=_NS(initialized=True),
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        submit_order=lambda order: calls.append(("submit", order)),
        _submit_entry=lambda *args: calls.append(("enter",) + args) or True,
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_clear_position_state", "_trade"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def test_exit_latch_closes_reduce_only_until_flat_without_pending():
    stub, calls, state = _stop_stub(long=True)
    assert stub._latch_exit(True) is True
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True
    state["pending"] = True
    assert stub._latch_exit(False) is True and stub._exit_pending is True
    state["pending"] = False
    assert stub._latch_exit(False) is False and stub._exit_pending is False


def test_stop_hit_uses_actual_average_entry_with_scaled_boundaries():
    stub, _, _ = _stop_stub(long=True, avg_px_open=100.0)
    assert stub._stop_hit(101.0, 90.01, is_long=True) is False
    assert stub._stop_hit(101.0, 90.0, is_long=True) is True
    stub2, _, _ = _stop_stub(short=True, avg_px_open=100.0)
    assert stub2._stop_hit(109.99, 99.0, is_long=False) is False
    assert stub2._stop_hit(110.0, 99.0, is_long=False) is True
    stub3, _, _ = _stop_stub(long=True, open_positions=[])
    assert stub3._stop_hit(101.0, 99.0, is_long=True) is True




def test_source_close_relative_stop_latches_reduce_only_close():
    stub, calls, _ = _stop_stub(long=True, avg_px_open=100.0)
    stub._active_stop = 95.0
    stub._trade(_market_bar(101.0, 94.0, 96.0), 96.0, 95.0, 94.0, 95.5)
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._direction == 0


def test_entry_stop_bounds_cumulative_loss_even_when_source_stop_trails_down():
    stub, calls, _ = _stop_stub(long=True, avg_px_open=100.0)
    stub._active_stop = 85.0
    stub._trade(_market_bar(92.0, 89.9, 91.0), 91.0, 93.0, 94.0, 93.5)
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]


def test_long_cross_enters_through_sizing_when_flat():
    stub, calls, _ = _stop_stub()
    stub._trade(_market_bar(102.0, 99.0, 101.0), 101.0, 99.0, 100.0, 100.5)
    assert calls == [("enter", 1, 101.0)]
    assert stub._direction == 1 and stub._active_stop == _pytest.approx(90.9)


def test_no_entry_while_position_open_or_order_pending():
    stub, calls, _ = _stop_stub(long=True, avg_px_open=100.0)
    stub._direction = 0
    stub._trade(_market_bar(102.0, 99.0, 101.0), 101.0, 99.0, 100.0, 100.5)
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, _ = _stop_stub(pending=True)
    stub2._trade(_market_bar(102.0, 99.0, 101.0), 101.0, 99.0, 100.0, 100.5)
    assert calls2 == []


def test_latched_exit_blocks_entries_until_flat_without_pending():
    stub, calls, state = _stop_stub(pending=True)
    stub._exit_pending = True
    stub._trade(_market_bar(102.0, 99.0, 101.0), 101.0, 99.0, 100.0, 100.5)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    stub._trade(_market_bar(102.0, 99.0, 101.0), 101.0, 99.0, 100.0, 100.5)
    assert stub._exit_pending is False and calls[-1] == ("enter", 1, 101.0)


if __name__ == "__main__":
    unittest.main()
