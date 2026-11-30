from __future__ import annotations

import json
from pathlib import Path
import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

from strategies.swing_hull_rsi_ema import SwingHullRsiEmaStrategy
from strategies.swing_hull_rsi_ema import SwingHullRsiEmaStrategyConfig
from strategies.swing_hull_rsi_ema.strategy import SwingHullRsiEmaSignal
from strategies.swing_hull_rsi_ema.strategy import evaluate_entry
from strategies.swing_hull_rsi_ema.strategy import exponential_moving_average
from strategies.swing_hull_rsi_ema.strategy import hull_moving_average
from strategies.swing_hull_rsi_ema.strategy import relative_strength_index
from strategies.swing_hull_rsi_ema.strategy import weighted_moving_average


class IndicatorTest(unittest.TestCase):
    def test_weighted_average_weights_the_newest_value_most(self) -> None:
        self.assertAlmostEqual(weighted_moving_average([1.0, 2.0, 3.0], 3), 14.0 / 6.0)

    def test_ema_uses_a_simple_average_seed(self) -> None:
        self.assertIsNone(exponential_moving_average([1.0, 2.0], 3))
        self.assertAlmostEqual(exponential_moving_average([1.0, 2.0, 3.0, 5.0], 3), 3.5)

    def test_hull_average_preserves_a_constant_series(self) -> None:
        self.assertAlmostEqual(hull_moving_average([7.0] * 30, 16), 7.0)

    def test_rsi_reaches_limits_for_one_way_changes(self) -> None:
        self.assertEqual(relative_strength_index([float(value) for value in range(20)], 14), 100.0)
        self.assertEqual(relative_strength_index([float(value) for value in range(20, 0, -1)], 14), 0.0)


class SignalTest(unittest.TestCase):
    def test_entry_rules_preserve_the_original_direction_and_asymmetry(self) -> None:
        self.assertEqual(
            evaluate_entry(
                close=99.0,
                previous_close=102.0,
                current_hull=11.0,
                previous_hull=10.0,
                current_fast=100.0,
                previous_fast=101.0,
                current_slow=98.0,
            ),
            "LONG",
        )
        self.assertEqual(
            evaluate_entry(
                close=97.0,
                previous_close=102.0,
                current_hull=10.0,
                previous_hull=10.0,
                current_fast=96.0,
                previous_fast=101.0,
                current_slow=98.0,
            ),
            "SHORT",
        )

    def test_source_defaults_are_accepted_explicitly(self) -> None:
        signal = SwingHullRsiEmaSignal(
            period=500,
            rsi_length=14,
            over_sold=70,
            over_bought=30,
            fast_length=59,
            slow_length=96,
        )
        result = signal.update(100.0)
        self.assertIsNone(result.entry_side)
        self.assertFalse(result.close_long)
        self.assertFalse(result.close_short)

    def test_rsi_crossings_preserve_named_exit_directions(self) -> None:
        signal = SwingHullRsiEmaSignal(
            period=5,
            rsi_length=2,
            over_sold=70,
            over_bought=30,
            fast_length=2,
            slow_length=3,
        )
        outputs = [signal.update(value) for value in (1.0, 2.0, 3.0, 2.0, 1.0, 3.0)]
        self.assertTrue(any(output.close_short for output in outputs))
        self.assertTrue(any(output.close_long for output in outputs))


class PackageTest(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]
        config = SwingHullRsiEmaStrategyConfig(**strategy)
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, config.period)

    def test_package_exports_exactly_one_concrete_pair(self) -> None:
        import strategies.swing_hull_rsi_ema as package

        config_types = {
            value
            for value in vars(package).values()
            if isinstance(value, type) and issubclass(value, StrategyConfig) and value is not StrategyConfig
        }
        strategy_types = {
            value
            for value in vars(package).values()
            if isinstance(value, type) and issubclass(value, Strategy) and value is not Strategy
        }
        self.assertEqual(config_types, {SwingHullRsiEmaStrategyConfig})
        self.assertEqual(strategy_types, {SwingHullRsiEmaStrategy})


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.swing_hull_rsi_ema import strategy as _module
from strategies.swing_hull_rsi_ema.strategy import SwingHullRsiEmaStrategy as _Strategy
from strategies.swing_hull_rsi_ema.strategy import SwingHullRsiEmaStrategyConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]


def _v3_preset(name: str = "default") -> dict:
    return _json.loads((_PACKAGE / f"configs/{name}.json").read_text())


def _v3_config(**overrides):
    from nautilus_trader.model.data import BarType
    from nautilus_trader.model.identifiers import InstrumentId

    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "swing-hull-rsi-ema"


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
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.5, 'max_total_exposure_fraction': 0.4},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
    {'signal_bar_spec': '4-HOUR-LAST-INTERNAL'},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _Strategy(_v3_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def test_preset_variants_editable_and_directionality():
    preset = _v3_preset()
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    lev = preset["strategy"]["leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue["default_leverage"] == lev
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["editable"] is True
    for d in manifest["parameter_definitions"]:
        assert set(d) <= {"name", "path", "role", "value_source", "editable", "value_type", "unit",
                          "constraints", "description"}
        assert d["value_type"] in {"number", "integer", "boolean", "string"}
    for text in manifest["limitations"] + manifest["capabilities"]:
        assert len(text) <= 256
    cfg = preset["strategy"]
    # Source fixed order_cash 10000 at the original venue leverage 10.
    assert cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"] == pytest.approx(10000.0)


# --- exits, latch, restart and reversal behaviour --------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTR = "X-PERP.BINANCE"


def _mbar(high=101.0, low=99.0, close=100.0, open_=None, volume=1.0, ts=10**18):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type=_BT, high=f(high), low=f(low), close=f(close),
               open=f(close if open_ is None else open_), volume=f(volume), ts_event=ts)


_BT = "BT"


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, methods=(), **extra):
    calls = []
    live = {"long": long, "short": short, "pending": pending,
            "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{k: getattr(full, k) for k in full.__struct_fields__})
    cfg.instrument_id = _INSTR
    cfg.bar_type = _BT
    stub = _NS(
        id="S-1", signal_bar_type=_BT, instrument=object(), config=cfg,
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"],
                  orders_open=lambda **kw: [1] if live["pending"] else [],
                  orders_inflight=lambda **kw: []),
        _exit_pending=False, _deferred_entry=None,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price=None, *a, **k: calls.append(("enter", side)),
    )
    for key, value in extra.items():
        setattr(stub, key, value)
    for name in ("_has_pending", "_has_pending_orders", "_latch_exit", "_is_flat", "_entry_price",
                 "on_position_closed", "_stop_hit", *methods):
        if hasattr(_Strategy, name):
            setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _closed():
    return _NS(instrument_id=_INSTR)


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


from nautilus_trader.model.enums import TriggerType as _Trigger

_SIG = _module.SwingSignal


def _h(signal=None, *, stop_orders=(), **kw):
    stub, calls, live = _stub(methods=("_process_bar", "_enter", "_has_protective_stop", "_restore_stop"), **kw)
    live["stop_orders"] = list(stop_orders)
    stub.cache.orders_open = lambda **k: ([_NS(is_reduce_only=False)] if live["pending"] else []) + live["stop_orders"]
    stub.signal = _NS(update=lambda close: signal or _SIG(None, False, False))
    stub._entry_orders = {}
    stub._open = lambda side, close: calls.append(("open", side))
    stub.instrument = _NS(price_increment=_NS(as_double=lambda: 0.01), make_price=lambda p: round(p, 2))
    stub.order_factory = _NS(stop_market=lambda **k: k)
    stub.submit_order = lambda order: calls.append(("submit", order))
    return stub, calls, live


def test_flat_entry_opens():
    stub, calls, _ = _h(_SIG("LONG", False, False))
    _Strategy._process_bar(stub, _mbar(), allow_orders=True)
    assert calls == [("cancel",), ("open", "LONG")]


def test_same_side_signal_does_not_add():
    stub, calls, _ = _h(_SIG("LONG", False, False), long=True, stop_orders=[_NS(is_reduce_only=True)])
    _Strategy._process_bar(stub, _mbar(), allow_orders=True)
    assert calls == []


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live = _h(_SIG("SHORT", False, False), long=True, stop_orders=[_NS(is_reduce_only=True)])
    _Strategy._process_bar(stub, _mbar(), allow_orders=True)
    assert calls == [("cancel",), ("close", True)] and stub._deferred_entry == ("SHORT", 100.0)
    _Strategy.on_position_closed(stub, _closed())  # still long -> nothing
    assert ("open", "SHORT") not in calls
    _flat(live)
    live["stop_orders"] = []
    stub._deferred_entry = ("SHORT", 100.0)
    live["pending"] = True
    _Strategy.on_position_closed(stub, _closed())
    assert ("open", "SHORT") not in calls
    live["pending"] = False
    stub._deferred_entry = ("SHORT", 100.0)
    _Strategy.on_position_closed(stub, _closed())
    assert calls[-1] == ("open", "SHORT")


def test_rsi_exit_latches_reduce_only_close():
    stub, calls, live = _h(_SIG(None, True, False), long=True, stop_orders=[_NS(is_reduce_only=True)])
    _Strategy._process_bar(stub, _mbar(), allow_orders=True)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["stop_orders"] = []
    live["pending"] = True
    stub.signal = _NS(update=lambda close: _SIG("LONG", False, False))
    _Strategy._process_bar(stub, _mbar(), allow_orders=True)
    assert stub._exit_pending and ("open", "LONG") not in calls


def test_restart_rebuilds_reduce_only_stop_from_avg_px_open():
    stub, calls, live = _h(long=True, avg=150.0)
    live["positions"][0].quantity = 2.0
    _Strategy._process_bar(stub, _mbar(close=149.0), allow_orders=True)
    assert len(calls) == 1 and calls[0][0] == "submit"
    order = calls[0][1]
    assert order["reduce_only"] is True and order["trigger_price"] == pytest.approx(142.5)
    assert order["order_side"] == _Side.SELL and order["trigger_type"] == _Trigger.LAST_PRICE
    assert order["quantity"] == 2.0


def test_restart_through_rebuilt_stop_is_closed():
    stub, calls, _ = _h(long=True, avg=150.0)
    _Strategy._process_bar(stub, _mbar(close=142.5), allow_orders=True)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _h(long=True, record=False)
    _Strategy._process_bar(stub, _mbar(), allow_orders=True)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_entry_in_flight_blocks_new_decisions():
    stub, calls, _ = _h(_SIG("LONG", False, False))
    stub._entry_orders = {"O-1": ("LONG", 1.0)}
    _Strategy._process_bar(stub, _mbar(), allow_orders=True)
    assert calls == []


def test_fill_places_reduce_only_stop():
    stub, calls, _ = _h()
    stub._entry_orders = {"O-1": ("SHORT", 3.0)}
    event = _NS(client_order_id="O-1", last_px=_NS(as_double=lambda: 150.0))
    _Strategy.on_order_filled(stub, event)
    order = calls[-1][1]
    assert order["reduce_only"] is True and order["order_side"] == _Side.BUY
    assert order["trigger_price"] == pytest.approx(157.5) and order["quantity"] == 3.0


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _h(long=True)
    stub.unsubscribe_bars = lambda bt: calls.append(("unsubscribe",))
    _Strategy.on_stop(stub)
    assert calls == [("cancel",), ("close", True), ("unsubscribe",)]


if __name__ == "__main__":
    unittest.main()
