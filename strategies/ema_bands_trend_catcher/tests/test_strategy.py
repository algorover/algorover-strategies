import inspect
import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

import strategies.ema_bands_trend_catcher as package
from strategies.ema_bands_trend_catcher.strategy import EmaBandsTrendCatcher


class EmaBandsTrendCatcherTest(unittest.TestCase):
    """Focused tests for package exports and FMZ breakout comparisons."""

    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        concrete_configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value is not StrategyConfig
            and issubclass(value, StrategyConfig)
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value is not Strategy
            and issubclass(value, Strategy)
        ]

        self.assertEqual(concrete_configs, [package.EmaBandsTrendCatcherConfig])
        self.assertEqual(concrete_strategies, [package.EmaBandsTrendCatcher])

    def test_crossing_high_band_returns_long(self) -> None:
        direction = EmaBandsTrendCatcher._breakout_direction(
            open_price=99.0,
            close_price=101.0,
            high_ema=100.0,
            low_ema=98.0,
            previous_close=99.0,
            previous_high_ema=100.0,
            previous_low_ema=98.0,
        )
        self.assertEqual(direction, "long")

    def test_wiggle_above_high_band_uses_previous_values(self) -> None:
        direction = EmaBandsTrendCatcher._breakout_direction(
            open_price=101.0,
            close_price=102.0,
            high_ema=100.0,
            low_ema=98.0,
            previous_close=100.0,
            previous_high_ema=100.0,
            previous_low_ema=98.0,
        )
        self.assertEqual(direction, "long")

    def test_crossing_low_band_returns_short(self) -> None:
        direction = EmaBandsTrendCatcher._breakout_direction(
            open_price=99.0,
            close_price=97.0,
            high_ema=100.0,
            low_ema=98.0,
            previous_close=99.0,
            previous_high_ema=100.0,
            previous_low_ema=98.0,
        )
        self.assertEqual(direction, "short")

    def test_band_touch_does_not_trigger(self) -> None:
        direction = EmaBandsTrendCatcher._breakout_direction(
            open_price=99.0,
            close_price=100.0,
            high_ema=100.0,
            low_ema=98.0,
            previous_close=101.0,
            previous_high_ema=100.0,
            previous_low_ema=98.0,
        )
        self.assertIsNone(direction)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json
from pathlib import Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest as _pytest

from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide as _OrderSide
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.ema_bands_trend_catcher import strategy as _module
from strategies.ema_bands_trend_catcher.strategy import EmaBandsTrendCatcher as _Strategy
from strategies.ema_bands_trend_catcher.strategy import EmaBandsTrendCatcherConfig as _Config

_PACKAGE = Path(__file__).resolve().parents[1]
_SLUG = "ema-bands-trend-catcher"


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


@_pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.01}, {"stop_loss_pct": 100.0},
])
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
    # Legacy fixed 1 SOL at the 2026-05-22..08-19 median SOLUSDT close 75.065.
    assert strategy.config.leverage * strategy.config.order_fraction * 100000.0 == _pytest.approx(75.065, rel=0.01)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


_BAR = _BarType.from_str(_v3_preset()["strategy"]["bar_type"])
_INSTRUMENT = _InstrumentId.from_str(_v3_preset()["strategy"]["instrument_id"])


def _market_bar(high, low, close, open_=None):
    open_ = close if open_ is None else open_
    return _NS(bar_type=_BAR, high=_NS(as_double=lambda: high), low=_NS(as_double=lambda: low),
               close=_NS(as_double=lambda: close), open=_NS(as_double=lambda: open_), ts_event=0)


_OVERRIDDEN = {"_enter", "_has_pending", "_update_indicators", "_indicators_ready",
               "_breakout_direction", "on_bar", "on_position_closed", "_qty"}


def _stub(*, long=False, short=False, avg_px_open=100.0, pending=False, direction=None):
    calls = []
    box = {"positions": [_NS(avg_px_open=avg_px_open)] if (long or short) else [],
           "pending": pending, "long": long, "short": short}
    stub = _NS(
        id="S-1", instrument=object(), config=_v3_config(), stopping=False,
        portfolio=_NS(is_net_long=lambda i: box["long"], is_net_short=lambda i: box["short"]),
        cache=_NS(positions_open=lambda **kw: box["positions"]),
        _exit_pending=False, pending_direction=None,
        previous_close=None, previous_high_ema=None, previous_low_ema=None,
        high_ema=_NS(value=110.0), low_ema=_NS(value=90.0),
        _has_pending=lambda: box["pending"],
        _update_indicators=lambda bar: None, _indicators_ready=lambda: True,
        _breakout_direction=lambda **kw: direction,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda *args: calls.append(("enter",) + args),
    )
    for name, member in vars(_Strategy).items():
        if (name.startswith("_") and not name.startswith("__") and callable(member)
                and not isinstance(member, staticmethod) and name not in _OVERRIDDEN):
            setattr(stub, name, _MethodType(member, stub))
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


def test_long_stop_from_avg_fill_closes_reduce_only_and_latches_without_entry():
    stub, calls, _ = _stub(long=True, direction="long")
    _Strategy.on_bar(stub, _market_bar(101.0, 95.0, 96.0))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True and not _entries(calls)


def test_short_stop_from_avg_fill_uses_scaled_boundary():
    stub, calls, _ = _stub(short=True, avg_px_open=100.0)
    _Strategy.on_bar(stub, _market_bar(104.99, 99.0, 100.0))
    assert not calls
    _Strategy.on_bar(stub, _market_bar(105.0, 99.0, 100.0))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]


def test_restart_position_without_strategy_state_is_protected_from_avg_fill():
    # Fresh instance state (as after a restart): no pending direction, no latch, only the
    # live position with avg_px_open. The stop is rebuilt from the fill, not from memory.
    stub, calls, _ = _stub(long=True, avg_px_open=200.0)
    _Strategy.on_bar(stub, _market_bar(201.0, 191.0, 195.0))
    assert not calls
    _Strategy.on_bar(stub, _market_bar(196.0, 190.0, 191.0))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, box = _stub(long=True, direction="short")
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 99.5))
    assert calls == [("close", _INSTRUMENT, True)]
    assert stub.pending_direction == ("short", 99.5)
    box["positions"] = []
    box["long"] = False
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTRUMENT))
    assert calls[-1] == ("enter", "short", 99.5)
    assert stub.pending_direction is None


def test_reversal_not_opened_while_opposite_side_open_or_pending():
    stub, calls, _ = _stub(long=True, direction="short")
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 99.5))
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTRUMENT))
    assert not _entries(calls)
    stub2, calls2, box2 = _stub(long=True, direction="short")
    _Strategy.on_bar(stub2, _market_bar(101.0, 99.0, 99.5))
    box2["positions"] = []
    box2["pending"] = True
    _Strategy.on_position_closed(stub2, _NS(instrument_id=_INSTRUMENT))
    assert not _entries(calls2)


def test_latched_exit_blocks_entries_until_flat_without_pending():
    stub, calls, box = _stub(pending=True, direction="long")
    stub._exit_pending = True
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not _entries(calls)
    box["pending"] = False
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", "long", 100.0)


if __name__ == "__main__":
    unittest.main()
