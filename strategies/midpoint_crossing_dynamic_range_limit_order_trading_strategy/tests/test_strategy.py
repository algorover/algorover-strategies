from __future__ import annotations

import json
import unittest
from datetime import datetime
from datetime import timezone
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.midpoint_crossing_dynamic_range_limit_order_trading_strategy as strategy_package
from strategies.midpoint_crossing_dynamic_range_limit_order_trading_strategy.strategy import DynamicRange
from strategies.midpoint_crossing_dynamic_range_limit_order_trading_strategy.strategy import MidpointCrossingDynamicRangeLimitOrderTradingStrategyConfig
from strategies.midpoint_crossing_dynamic_range_limit_order_trading_strategy.strategy import source_session_state
from strategies.midpoint_crossing_dynamic_range_limit_order_trading_strategy.strategy import source_signal


def timestamp_ns(hour: int, minute: int) -> int:
    """Return a stable UTC nanosecond timestamp for session tests."""
    value = datetime(2026, 1, 2, hour, minute, tzinfo=timezone.utc)
    return int(value.timestamp() * 1_000_000_000)


class DynamicRangeTest(unittest.TestCase):
    def test_source_default_waits_until_after_thirty_bars(self) -> None:
        dynamic_range = DynamicRange(lookback=30)
        for index in range(30):
            dynamic_range.update(100.0 + index, 90.0 + index)
            self.assertIsNone(dynamic_range.midpoint)
        dynamic_range.update(130.0, 120.0)
        self.assertEqual(dynamic_range.high, 130.0)
        self.assertEqual(dynamic_range.low, 91.0)
        self.assertEqual(dynamic_range.midpoint, 110.5)


class SourceSignalTest(unittest.TestCase):
    def test_long_and_short_directions_match_midpoint_crossings(self) -> None:
        self.assertEqual(
            source_signal(
                previous_close=99.0,
                previous_midpoint=100.0,
                close=101.0,
                midpoint=100.0,
                in_session=True,
            ),
            1,
        )
        self.assertEqual(
            source_signal(
                previous_close=101.0,
                previous_midpoint=100.0,
                close=99.0,
                midpoint=100.0,
                in_session=True,
            ),
            -1,
        )

    def test_signal_is_disabled_outside_source_session(self) -> None:
        self.assertEqual(
            source_signal(
                previous_close=99.0,
                previous_midpoint=100.0,
                close=101.0,
                midpoint=100.0,
                in_session=False,
            ),
            0,
        )

    def test_source_session_boundaries_are_inclusive(self) -> None:
        self.assertEqual(source_session_state(timestamp_ns(9, 29)), (False, False))
        self.assertEqual(source_session_state(timestamp_ns(9, 30)), (True, False))
        self.assertEqual(source_session_state(timestamp_ns(15, 0)), (True, True))
        self.assertEqual(source_session_state(timestamp_ns(15, 1)), (False, True))


class ConfigurationTest(unittest.TestCase):
    def test_explicit_config_preserves_fmz_numeric_default(self) -> None:
        config = MidpointCrossingDynamicRangeLimitOrderTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            lookback=30,
        )
        self.assertEqual(config.lookback, 30)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = MidpointCrossingDynamicRangeLimitOrderTradingStrategyConfig(
            instrument_id=InstrumentId.from_str(values["instrument_id"]),
            bar_type=BarType.from_str(values["bar_type"]),
            lookback=values["lookback"],
            warmup_days=values["warmup_days"],
            trade_start_ns=values["trade_start_ns"],
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))


class PackageExportTest(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        exported = [getattr(strategy_package, name) for name in strategy_package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(len(configs), 1)
        self.assertEqual(len(strategies), 1)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402

from strategies.midpoint_crossing_dynamic_range_limit_order_trading_strategy import strategy as strategy_module  # noqa: E402
from strategies.midpoint_crossing_dynamic_range_limit_order_trading_strategy.strategy import MidpointCrossingDynamicRangeLimitOrderTradingStrategy  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "SOLUSDT-PERP.BINANCE"
STRATEGY_CLS = MidpointCrossingDynamicRangeLimitOrderTradingStrategy
SIZING = "_qty"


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
        result = getattr(STRATEGY_CLS, SIZING)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, order_fraction=0.01, max_total_exposure_fraction=0.04,
                             max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, order_fraction=0.01, max_total_exposure_fraction=0.04,
                             max_equivalent_leverage=20.0))
    _event(capsys)
    expected = _preset()["strategy"]["initial_capital"] * 0.01 / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _manifest()["slug"]


def test_preset_sizing_keeps_about_one_unit_at_median_price(capsys):
    cfg = _preset()["strategy"]
    stub = _sizing_stub()
    stub.instrument.multiplier = 1.0
    snapshot = SimpleNamespace(current_equity=cfg["initial_capital"], current_gross_exposure=0.0,
                               reserved_open_order_exposure=0.0)
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot):
        quantity = STRATEGY_CLS._qty(stub, 75.065)
    assert float(quantity) == pytest.approx(1.0, abs=0.01)
    assert _event(capsys)["event"] == "order_sizing.approved"


def test_second_side_limit_allowed_then_replacement_transient_allowed_then_rejected(capsys):
    stub = _sizing_stub()
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction  # Explicit ladder test cap.
    cfg = stub.config
    leg = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    assert _size(stub, reserved=leg) is not None
    assert _event(capsys)["event"] == "order_sizing.approved"
    assert _size(stub, reserved=2 * leg) is not None
    assert _event(capsys)["event"] == "order_sizing.approved"
    assert _size(stub, reserved=3 * leg) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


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


BAR = BarType.from_str("SOLUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar(hour=12, high=101.0, low=99.0, close=100.0):
    return SimpleNamespace(bar_type=BAR, ts_event=timestamp_ns(hour, 0),
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _stub(*, long=False, pending=False, pairs=None):
    calls = []
    book = {"long": long, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, trade_start_ns=1),
        portfolio=SimpleNamespace(is_net_long=lambda i: book["long"], is_net_short=lambda i: False),
        cache=SimpleNamespace(orders_open=lambda **kw: [1] if book["pending"] else [],
                              orders_inflight=lambda **kw: []),
        dynamic_range=DynamicRange(lookback=2),
        _previous_close=None, _previous_midpoint=None,
        _entry_levels={"e": 1}, _pending_entry_by_side={1: "e"},
        _protective_pairs={} if pairs is None else pairs, _exit_pending=False,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda **kw: calls.append(("enter", kw["signal"])),
        _cancel_protective_orders=lambda: calls.append(("cancel_pairs",)),
    )
    for name in ("_latch_exit", "_has_pending", "_has_open_position", "_process_bar"):
        setattr(stub, name, MethodType(getattr(STRATEGY_CLS, name), stub))
    return stub, calls, book


def test_unprotected_position_after_restart_is_closed_and_latched():
    stub, calls, book = _stub(long=True)
    stub._process_bar(_bar(), allow_orders=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    assert stub._entry_levels == {} and stub._pending_entry_by_side == {}
    # Still not flat: keep closing, no entry.
    stub._process_bar(_bar(), allow_orders=True)
    assert calls[-1] == ("close", INSTRUMENT, True)
    book["long"], book["pending"] = False, True
    stub._process_bar(_bar(), allow_orders=True)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    book["pending"] = False
    stub._process_bar(_bar(), allow_orders=True)
    assert stub._exit_pending is False


def test_protected_position_is_not_latched():
    stub, calls, _ = _stub(long=True, pairs={"stop": ("a", "b")})
    stub._process_bar(_bar(), allow_orders=True)
    assert calls == [] and stub._exit_pending is False


def test_session_close_still_closes_protected_position():
    stub, calls, _ = _stub(long=True, pairs={"stop": ("a", "b")})
    stub._process_bar(_bar(hour=15), allow_orders=True)
    assert calls == [("cancel_pairs",), ("close", INSTRUMENT, True)]


def test_flat_crossing_submits_entry():
    stub, calls, _ = _stub()
    for bar in [_bar(high=102.0, low=100.0, close=101.0)] * 3:
        stub._process_bar(bar, allow_orders=True)
    stub._previous_close = 100.0
    stub._process_bar(_bar(high=102.0, low=100.0, close=101.5), allow_orders=True)
    assert calls == [("enter", 1)]


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return MidpointCrossingDynamicRangeLimitOrderTradingStrategyConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.001},
    {"max_total_exposure_fraction": 1.5},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        STRATEGY_CLS(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = STRATEGY_CLS(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = _manifest()
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(item) <= 256 for item in manifest["limitations"])


if __name__ == "__main__":
    unittest.main()
