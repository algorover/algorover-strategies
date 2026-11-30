from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

import strategies.four_hour_cci_reversal as strategy_package
from strategies.four_hour_cci_reversal.strategy import FourHourCciReversal
from strategies.four_hour_cci_reversal.strategy import FourHourCciReversalConfig
from strategies.four_hour_cci_reversal.strategy import cci
from strategies.four_hour_cci_reversal.strategy import crossed_above
from strategies.four_hour_cci_reversal.strategy import crossed_below


class FourHourCciReversalTests(unittest.TestCase):
    def test_cci_matches_pine_mean_deviation_formula(self) -> None:
        self.assertAlmostEqual(cci((1.0, 2.0, 3.0)), 100.0)
        self.assertEqual(cci((2.0, 2.0, 2.0)), 0.0)

    def test_signal_rules_use_source_cross_directions(self) -> None:
        self.assertTrue(crossed_above(-160.0, -140.0, -150.0))
        self.assertFalse(crossed_above(-140.0, -160.0, -150.0))
        self.assertTrue(crossed_below(160.0, 140.0, 150.0))
        self.assertFalse(crossed_below(140.0, 160.0, 150.0))

    def test_invalid_threshold_order_is_rejected(self) -> None:
        config = FourHourCciReversalConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
            oversold=150.0,
            overbought=-150.0,
        )
        with self.assertRaisesRegex(ValueError, "oversold"):
            FourHourCciReversal(config)

    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        """Discovery must export exactly one concrete config and one concrete strategy."""

        exported = [getattr(strategy_package, name) for name in strategy_package.__all__]
        configs = [value for value in exported if issubclass(value, StrategyConfig)]
        strategies = [value for value in exported if issubclass(value, Strategy)]
        self.assertEqual(configs, [FourHourCciReversalConfig])
        self.assertEqual(strategies, [FourHourCciReversal])

    def test_default_config_and_marketplace_preserve_contract(self) -> None:
        """The selected backtest preset stays within the migration plan contract."""

        package_dir = Path(__file__).resolve().parents[1]
        default = json.loads((package_dir / "configs/default.json").read_text())
        marketplace = json.loads((package_dir / "marketplace.json").read_text())
        strategy = default["strategy"]
        self.assertIn(
            strategy["instrument_id"],
            {
                "BTCUSDT-PERP.BINANCE",
                "ETHUSDT-PERP.BINANCE",
                "SOLUSDT-PERP.BINANCE",
                "HYPEUSDT-PERP.BINANCE",
            },
        )
        self.assertEqual(
            strategy["bar_type"],
            f"{strategy['instrument_id']}-4-HOUR-LAST-EXTERNAL",
        )
        self.assertIn(strategy["cci_length"], {8, 11, 14})
        self.assertIn(strategy["oversold"], {-175.0, -150.0, -125.0})
        self.assertEqual(strategy["overbought"], -strategy["oversold"])
        self.assertEqual(strategy["take_profit_pct"], 1.0)
        self.assertEqual(strategy["stop_loss_pct"], 0.5)
        self.assertEqual(strategy["warmup_days"], 2)
        self.assertTrue(marketplace["version"])  # version is bumped by the batch orchestrator


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide as _Side
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.four_hour_cci_reversal import strategy as strategy_module
from strategies.four_hour_cci_reversal import FourHourCciReversal as _Strategy, FourHourCciReversalConfig as _Config

PACKAGE = _Path(__file__).resolve().parents[1]
SLUG = "four-hour-cci-reversal"
V3_INSTRUMENT = "V3TEST-PERP.BINANCE"
V3_BAR = _BarType.from_str("V3TEST-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")


def _preset() -> dict:
    return _json.loads((PACKAGE / "configs/default.json").read_text())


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
    with _patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    cfg = _preset()["strategy"]
    assert float(one) == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert float(two) == pytest.approx(2 * float(one), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG == _json.loads((PACKAGE / "marketplace.json").read_text())["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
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


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _Strategy(_config())
    manifest = _json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= {
        c["kind"] for c in manifest["risk_controls"]}
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert manifest["execution_profile"]["shorting_required"] is True


def _market_bar(high, low, close):
    return _NS(bar_type=V3_BAR, high=_NS(as_double=lambda: high),
               low=_NS(as_double=lambda: low), close=_NS(as_double=lambda: close), ts_event=0)


def _bar_stub(*, long=False, short=False, pending=False, cross=(None, None), avg_px_open=100.0,
              open_positions=None):
    """cross = (low_cci, high_cci) this bar; previous values are fixed at the thresholds."""
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    low_cci = -130.0 if cross[0] is None else cross[0]
    high_cci = 130.0 if cross[1] is None else cross[1]
    stub = _NS(
        id="S-1", instrument=object(),
        config=_NS(instrument_id=V3_INSTRUMENT, bar_type=V3_BAR, stop_loss_pct=0.5,
                   take_profit_pct=1.0, oversold=-125.0, overbought=125.0),
        portfolio=_NS(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _previous_high_cci=125.0, _previous_low_cci=-125.0,
        _update_cci=lambda bar: (high_cci, low_cci),
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_take_profit_hit", "_latch_exit", "_is_flat", "_average_entry"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


LONG_CROSS = (-120.0, None)
SHORT_CROSS = (None, 120.0)


def test_long_stop_from_average_entry_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    _Strategy.on_bar(stub, _market_bar(100.5, 99.51, 100.0))
    assert calls == []
    _Strategy.on_bar(stub, _market_bar(100.5, 99.5, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    _Strategy.on_bar(stub, _market_bar(100.49, 99.5, 100.0))
    assert calls == []
    _Strategy.on_bar(stub, _market_bar(100.5, 99.5, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_take_profit_closes_reduce_only_without_latch():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    _Strategy.on_bar(stub, _market_bar(101.0, 99.9, 100.8))
    assert calls == [("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is False and stub._deferred_entry is None


def test_restart_position_without_recorded_state_is_protected_from_average_entry():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    _Strategy.on_bar(stub, _market_bar(200.5, 199.0, 199.5))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    stub2, calls2, _ = _bar_stub(long=True, open_positions=[])
    _Strategy.on_bar(stub2, _market_bar(100.1, 99.9, 100.0))
    assert ("close", V3_INSTRUMENT, True) in calls2 and stub2._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, cross=LONG_CROSS)
    stub._exit_pending = True
    _Strategy.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    stub._previous_low_cci = -125.0
    _Strategy.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", _Side.BUY, 100.0)


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, cross=LONG_CROSS)
    _Strategy.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert calls == [("close", V3_INSTRUMENT, True)]
    assert stub._deferred_entry == (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (_Side.BUY, 100.0)
    state["positions"] = []
    stub._has_pending = lambda: True
    _Strategy.on_position_closed(stub, _NS(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (_Side.BUY, 100.0)
    stub._has_pending = lambda: False
    _Strategy.on_position_closed(stub, _NS(instrument_id=V3_INSTRUMENT))
    assert calls[-1] == ("enter", _Side.BUY, 100.0) and stub._deferred_entry is None


def test_flat_entry_hold_and_pending_guard():
    stub, calls, _ = _bar_stub(cross=SHORT_CROSS)
    _Strategy.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert calls == [("enter", _Side.SELL, 100.0)]
    stub2, calls2, _ = _bar_stub(long=True, cross=LONG_CROSS)
    _Strategy.on_bar(stub2, _market_bar(100.1, 99.9, 100.0))
    assert calls2 == []
    stub3, calls3, _ = _bar_stub(cross=LONG_CROSS, pending=True)
    _Strategy.on_bar(stub3, _market_bar(100.1, 99.9, 100.0))
    assert calls3 == []


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}, {"oversold": 130.0}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
