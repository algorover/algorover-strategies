import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_moving_average_channel_trend import (
    DualMovingAverageChannelTrend,
    DualMovingAverageChannelTrendConfig,
)


BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
INSTRUMENT_ID = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")


class DualMovingAverageChannelTrendTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = DualMovingAverageChannelTrendConfig(
            instrument_id=INSTRUMENT_ID,
            bar_type=BAR_TYPE,
            short_ma_length=55,
            long_ma_length=300,
            ema1_length=576,
            ema2_length=676,
            initial_profit_level=9,
            trailing_stop_increment=3,
            warmup_days=30,
            initial_capital=1000.0,
            order_fraction=0.643191,
            max_total_exposure_fraction=0.78,
        )
        strategy = DualMovingAverageChannelTrend(config)
        self.assertEqual(config.short_ma_length, 55)
        self.assertEqual(config.long_ma_length, 300)
        self.assertEqual(config.ema1_length, 576)
        self.assertEqual(config.ema2_length, 676)
        self.assertEqual(config.initial_profit_level, 9)
        self.assertEqual(config.trailing_stop_increment, 3)
        self.assertIsInstance(strategy, DualMovingAverageChannelTrend)

    def test_crossover_offsets_preserve_long_and_short_direction(self) -> None:
        self.assertTrue(DualMovingAverageChannelTrend._cross_over(106, 105, 104, 105))
        self.assertFalse(DualMovingAverageChannelTrend._cross_over(104, 105, 106, 105))
        self.assertTrue(DualMovingAverageChannelTrend._cross_under(94, 95, 96, 95))
        self.assertFalse(DualMovingAverageChannelTrend._cross_under(96, 95, 94, 95))

    def test_distance_basis_and_close_based_price_exits(self) -> None:
        config = DualMovingAverageChannelTrendConfig(
            instrument_id=INSTRUMENT_ID,
            bar_type=BAR_TYPE,
            short_ma_length=2,
            long_ma_length=3,
            ema1_length=4,
            ema2_length=5,
            initial_capital=1000.0,
            order_fraction=0.643191,
            max_total_exposure_fraction=0.78,
        )
        strategy = DualMovingAverageChannelTrend(config)
        strategy._distance_basis = 140.0
        strategy._entry_close = 100.0
        self.assertTrue(strategy._price_exit(101.0, is_long=True, is_short=False))
        self.assertTrue(strategy._price_exit(98.0, is_long=True, is_short=False))
        self.assertTrue(strategy._price_exit(99.0, is_long=False, is_short=True))
        self.assertTrue(strategy._price_exit(102.0, is_long=False, is_short=True))
        self.assertFalse(strategy._price_exit(100.5, is_long=True, is_short=False))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(config_path.read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]
        config = DualMovingAverageChannelTrendConfig(
            **{
                **strategy_values,
                "instrument_id": InstrumentId.from_str(strategy_values["instrument_id"]),
                "bar_type": BarType.from_str(strategy_values["bar_type"]),
            },
        )
        self.assertGreater(config.long_ma_length, config.short_ma_length)
        self.assertGreaterEqual(config.warmup_days * 24, config.ema2_length)
        self.assertAlmostEqual(config.order_fraction * config.initial_capital, 643.191)
        self.assertTrue(str(config.bar_type).startswith(str(config.instrument_id)))
        self.assertEqual(preset["backtest"]["markets"][0]["bar_type"], str(config.bar_type))

    def test_local_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "dual_moving_average_channel_trend",
            strategies_root=Path(__file__).parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DualMovingAverageChannelTrend)
        self.assertIs(descriptor.config_cls, DualMovingAverageChannelTrendConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.dual_moving_average_channel_trend import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
V3_CLASS = strategy_module.DualMovingAverageChannelTrend
V3_CONFIG = strategy_module.DualMovingAverageChannelTrendConfig
SIZING = V3_CLASS._quantity
SLUG = "dual-moving-average-channel-trend"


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
        result = SIZING(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    capital = _preset()["strategy"]["initial_capital"]
    fraction = _preset()["strategy"]["order_fraction"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = capital * 1.0 * fraction / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG == _manifest()["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    order = cfg.initial_capital * cfg.max_equivalent_leverage
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    # At least one live order, and enough that one more order breaches the cap.
    existing = max(order, cap - order + 1.0)
    if kind == "position":
        kwargs = {"gross": existing}
    elif kind == "reservation":
        kwargs = {"reserved": existing}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return V3_CONFIG(**cfg)


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.9}, {"max_total_exposure_fraction": 1.5, "order_fraction": 0.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        V3_CLASS(_v3_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = V3_CLASS(_v3_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for block in [preset["backtest"], *preset["backtest"].get("venue_variants", {}).values()]:
        for venue in block["venues"].values():
            assert strategy.config.initial_capital == venue["starting_balance"]
            assert strategy.config.leverage == venue["default_leverage"]
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    assert {d["value_type"] for d in definitions.values()} <= {"number", "integer", "boolean", "string"}
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


from nautilus_trader.model.enums import OrderSide

V3_INSTRUMENT = "BTCUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _signal_stub(*, long=False, short=False, pending=False, signal=None,
                 avg_px_open=100.0, records=True, exits=False):
    calls = []
    state = {"long": long, "short": short, "pending": pending, "records": records,
             "signal": signal or {"long_entry": False, "short_entry": False}}

    def positions_open(**kw):
        if not (state["long"] or state["short"]):
            return []
        return [SimpleNamespace(avg_px_open=avg_px_open)] if state["records"] else []

    stub = SimpleNamespace(
        id="S-1", instrument=object(), signal_bar_type=V3_BAR,
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, stop_loss_pct=5.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=positions_open),
        _exit_pending=False, _deferred_entry=None, _entry_close=None,
        _advance=lambda close: state["signal"],
        _has_pending=lambda: state["pending"],
        _price_exit=lambda close, is_long, is_short: exits,
        _trailing_exit=lambda bar, is_long, is_short: False,
        _schedule_trailing_exit=lambda close, is_long, is_short: None,
        _clear_position_state=lambda: calls.append(("clear",)),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_latch_exit", "_stop_hit", "_is_flat", "_signal_entry"):
        setattr(stub, name, MethodType(getattr(V3_CLASS, name), stub))
    return stub, calls, state


def _bar(high, low, close):
    return SimpleNamespace(bar_type=V3_BAR,
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


LONG = {"long_entry": True, "short_entry": False}
SHORT = {"long_entry": False, "short_entry": True}


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def _closed(stub):
    V3_CLASS.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))


def test_v3_reversal_closes_first_and_opens_only_after_flat():
    stub, calls, state = _signal_stub(short=True, signal=LONG)
    V3_CLASS.on_bar(stub, _bar(102.0, 98.0, 101.0))
    assert ("close", V3_INSTRUMENT, True) in calls and not _entries(calls)
    _closed(stub)
    assert not _entries(calls)  # still exposed
    stub, calls, state = _signal_stub(short=True, signal=LONG)
    V3_CLASS.on_bar(stub, _bar(102.0, 98.0, 101.0))
    state["short"] = False
    state["pending"] = True
    _closed(stub)
    assert not _entries(calls)  # pending order
    stub, calls, state = _signal_stub(short=True, signal=LONG)
    V3_CLASS.on_bar(stub, _bar(102.0, 98.0, 101.0))
    state["short"] = False
    _closed(stub)
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0) and stub._deferred_entry is None
    assert stub._entry_close == 101.0


def test_v3_flat_entry_and_source_price_exit_reduce_only():
    stub, calls, _ = _signal_stub(signal=SHORT)
    V3_CLASS.on_bar(stub, _bar(102.0, 98.0, 101.0))
    assert calls == [("enter", OrderSide.SELL, 101.0)] and stub._entry_close == 101.0
    stub, calls, _ = _signal_stub(long=True, signal=LONG, exits=True)
    V3_CLASS.on_bar(stub, _bar(102.0, 98.0, 101.0))
    assert calls == [("close", V3_INSTRUMENT, True), ("clear",)]
    stub, calls, _ = _signal_stub(long=True, signal=LONG)
    V3_CLASS.on_bar(stub, _bar(102.0, 98.0, 101.0))
    assert calls == []


def test_v3_long_stop_uses_actual_average_entry_and_latches_without_entry():
    stub, calls, state = _signal_stub(long=True, avg_px_open=100.0)
    V3_CLASS.on_bar(stub, _bar(101.0, 95.01, 96.0))
    assert calls == []
    stub, calls, state = _signal_stub(long=True, signal=SHORT, avg_px_open=100.0)
    V3_CLASS.on_bar(stub, _bar(101.0, 95.0, 96.0))
    assert calls[:2] == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None and not _entries(calls)
    state["long"] = False
    state["pending"] = True
    V3_CLASS.on_bar(stub, _bar(101.0, 95.0, 96.0))
    assert stub._exit_pending is True and not _entries(calls)
    state["pending"] = False
    V3_CLASS.on_bar(stub, _bar(101.0, 95.0, 96.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.SELL, 96.0)


def test_v3_short_stop_and_unrecorded_position_close():
    stub, calls, _ = _signal_stub(short=True, avg_px_open=100.0)
    V3_CLASS.on_bar(stub, _bar(104.99, 99.0, 103.0))
    assert calls == []
    V3_CLASS.on_bar(stub, _bar(105.0, 99.0, 103.0))
    assert calls[:2] == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    stub, calls, _ = _signal_stub(long=True, records=False)
    V3_CLASS.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert ("close", V3_INSTRUMENT, True) in calls


if __name__ == "__main__":
    unittest.main()
