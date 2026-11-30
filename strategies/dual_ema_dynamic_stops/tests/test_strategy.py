import ast
import importlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from typing import cast
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from nautilus_trader.model.data import BarType
from nautilus_trader.model.events import PositionChanged
from nautilus_trader.model.events import PositionClosed
from nautilus_trader.model.events import PositionOpened
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_ema_dynamic_stops import (
    DualEmaDynamicStops,
)
from strategies.dual_ema_dynamic_stops import (
    DualEmaDynamicStopsConfig,
)


from strategies.dual_ema_dynamic_stops import strategy as strategy_module

PACKAGE_DIR = Path(__file__).resolve().parents[1]
PACKAGE = PACKAGE_DIR
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
STRATEGY_CLS = DualEmaDynamicStops
CONFIG_CLS = DualEmaDynamicStopsConfig
SIZING = "_quantity"


class DualEmaDynamicStopsTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = DualEmaDynamicStopsConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_ema_length=9,
            slow_ema_length=21,
            stop_loss_percent=5.0,
            take_profit_percent=10.0,
            warmup_days=30,
        )
        strategy = DualEmaDynamicStops(config)
        self.assertEqual(strategy.config.fast_ema_length, 9)
        self.assertEqual(strategy.config.slow_ema_length, 21)
        self.assertEqual(strategy.config.stop_loss_percent, 5.0)
        self.assertEqual(strategy.config.take_profit_percent, 10.0)

    def test_exit_thresholds_preserve_long_and_short_direction(self):
        check = DualEmaDynamicStops.exit_touched
        self.assertTrue(
            check(
                is_long=True,
                is_short=False,
                entry_price=100.0,
                high=101.0,
                low=95.0,
                stop_loss_percent=5.0,
                take_profit_percent=10.0,
            )
        )
        self.assertTrue(
            check(
                is_long=False,
                is_short=True,
                entry_price=100.0,
                high=101.0,
                low=90.0,
                stop_loss_percent=5.0,
                take_profit_percent=10.0,
            )
        )
        self.assertFalse(
            check(
                is_long=True,
                is_short=False,
                entry_price=100.0,
                high=109.9,
                low=95.1,
                stop_loss_percent=5.0,
                take_profit_percent=10.0,
            )
        )

    def test_ema_crosses_preserve_long_then_short_direction(self):
        config = DualEmaDynamicStopsConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_ema_length=2,
            slow_ema_length=3,
        )
        strategy = DualEmaDynamicStops(config)
        signals = [strategy._advance(close) for close in (5.0, 4.0, 3.0, 2.0, 10.0, 0.0)]
        self.assertEqual(signals[-2], (True, False))
        self.assertEqual(signals[-1], (False, True))

    def test_position_callbacks_track_entry_price(self):
        instrument_id = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
        strategy = DualEmaDynamicStops(
            DualEmaDynamicStopsConfig(
                instrument_id=instrument_id,
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            ),
        )
        opened = cast(
            PositionOpened,
            cast(object, SimpleNamespace(instrument_id=instrument_id, avg_px_open=101.5)),
        )
        changed = cast(
            PositionChanged,
            cast(object, SimpleNamespace(instrument_id=instrument_id, avg_px_open=102.5)),
        )
        closed = cast(
            PositionClosed,
            cast(object, SimpleNamespace(instrument_id=instrument_id)),
        )

        strategy.on_position_opened(opened)
        self.assertEqual(strategy._entry_price, 101.5)
        strategy.on_position_changed(changed)
        self.assertEqual(strategy._entry_price, 102.5)
        strategy.on_position_closed(closed)
        self.assertIsNone(strategy._entry_price)

    def test_default_preset_is_loadable_and_internally_consistent(self):
        document = json.loads((PACKAGE_DIR / "configs" / "default.json").read_text())
        strategy_data = document["strategy"]
        config = DualEmaDynamicStopsConfig(
            **{
                **strategy_data,
                "instrument_id": InstrumentId.from_str(strategy_data["instrument_id"]),
                "bar_type": BarType.from_str(strategy_data["bar_type"]),
            },
        )
        self.assertLess(config.fast_ema_length, config.slow_ema_length)
        market = document["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])

    def test_local_discovery_resolves_package(self):
        descriptor = resolve_strategy(
            "dual_ema_dynamic_stops", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.config_cls, DualEmaDynamicStopsConfig)
        self.assertIs(descriptor.strategy_cls, DualEmaDynamicStops)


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
        result = getattr(STRATEGY_CLS, SIZING)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    cfg = _preset()["strategy"]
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


BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False),
              entry_price=100.0):
    calls = []
    state = {"positions": [object()] if (long or short) else [], "long": long, "short": short}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_percent=5.0,
                               take_profit_percent=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _entry_price=entry_price if (long or short) else None,
        _exit_pending=False, _deferred_entry=None,
        _advance=lambda close: signals,
        _has_pending=lambda: pending,
        exit_touched=STRATEGY_CLS.exit_touched,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_latch_exit", "_is_flat", "_flip_to"):
        setattr(stub, name, MethodType(getattr(STRATEGY_CLS, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signals=(True, False))
    STRATEGY_CLS.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0)
    state["positions"] = []
    state["short"] = False
    STRATEGY_CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)
    assert stub._deferred_entry is None and stub._entry_price is None


def test_flip_not_opened_while_opposite_side_open_or_pending():
    stub, calls, _ = _bar_stub(long=True, signals=(False, True))
    STRATEGY_CLS.on_bar(stub, _market_bar(102.0, 98.0, 99.0))
    STRATEGY_CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(long=True, signals=(False, True))
    STRATEGY_CLS.on_bar(stub2, _market_bar(102.0, 98.0, 99.0))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    STRATEGY_CLS.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_flat_signal_enters_and_same_side_is_ignored():
    stub, calls, _ = _bar_stub(signals=(True, False))
    STRATEGY_CLS.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    assert calls == [("enter", OrderSide.BUY, 101.0)]
    stub2, calls2, _ = _bar_stub(long=True, signals=(True, False))
    STRATEGY_CLS.on_bar(stub2, _market_bar(102.0, 98.0, 101.0))
    assert calls2 == []


def test_stop_cancels_and_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True, signals=(False, True))
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 95.0, 96.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True)
    STRATEGY_CLS.on_bar(stub, _market_bar(104.9, 99.0, 102.0))
    assert calls == []
    STRATEGY_CLS.on_bar(stub, _market_bar(105.0, 99.0, 102.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_position_without_entry_price_is_closed():
    stub, calls, _ = _bar_stub(long=True)
    stub._entry_price = None
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=(True, False))
    stub._exit_pending = True
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CONFIG_CLS(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 1.0, "max_total_exposure_fraction": 0.9},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_percent": 0.05},
    {"stop_loss_percent": 25.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        STRATEGY_CLS(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = STRATEGY_CLS(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(1.0)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_percent"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


class MarketplaceInstallContractTest(unittest.TestCase):
    def test_loads_when_installed_under_marketplace_slug(self) -> None:
        installed_name = "dual_ema_indicator_smart_crossing_trading_system_with_dynamic_stop_loss_c80069f5"
        source = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "strategies"
            shutil.copytree(
                source,
                root / installed_name,
                ignore=shutil.ignore_patterns("tests", "__pycache__", "*.pyc", ".descriptor"),
            )
            (root / "__init__.py").write_text("", encoding="utf-8")
            saved = {
                key: sys.modules.pop(key)
                for key in list(sys.modules)
                if key == "strategies" or key.startswith("strategies.")
            }
            sys.path.insert(0, str(root.parent))
            try:
                importlib.invalidate_caches()
                module = importlib.import_module(f"strategies.{installed_name}")
                self.assertEqual(module.DualEmaDynamicStops.__name__, "DualEmaDynamicStops")
                self.assertEqual(
                    module.DualEmaDynamicStops.__module__,
                    f"strategies.{installed_name}.strategy",
                )
            finally:
                sys.path.remove(str(root.parent))
                for key in list(sys.modules):
                    if key == "strategies" or key.startswith("strategies."):
                        del sys.modules[key]
                sys.modules.update(saved)
                importlib.invalidate_caches()


if __name__ == "__main__":
    unittest.main()
