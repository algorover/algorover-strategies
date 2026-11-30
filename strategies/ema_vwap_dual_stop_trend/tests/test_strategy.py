import json
import unittest
from datetime import date
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ema_vwap_dual_stop_trend import EmaVwapDualStopTrend
from strategies.ema_vwap_dual_stop_trend import EmaVwapDualStopTrendConfig
from strategies.ema_vwap_dual_stop_trend.strategy import EmaVwapSignal
from strategies.ema_vwap_dual_stop_trend.strategy import TrendSignal
from strategies.ema_vwap_dual_stop_trend.strategy import stop_price


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class EmaVwapDualStopTrendTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = EmaVwapDualStopTrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            fast_period=5,
            slow_period=20,
            long_stop_percent=0.05,
            short_stop_percent=0.05,
            order_fraction=0.639393,
            warmup_days=1,
        )
        strategy = EmaVwapDualStopTrend(config)
        self.assertEqual(config.fast_period, 5)
        self.assertEqual(config.slow_period, 20)
        self.assertEqual(config.long_stop_percent, 0.05)
        self.assertEqual(config.short_stop_percent, 0.05)
        self.assertIsInstance(strategy, EmaVwapDualStopTrend)

    def test_signal_direction_and_vwap_filter(self) -> None:
        signal = EmaVwapSignal(fast_period=2, slow_period=3)
        day = date(2026, 8, 20)
        outputs = [
            signal.update(close, 1.0, day)
            for close in (3.0, 2.0, 1.0, 5.0, 8.0, 0.0)
        ]
        self.assertEqual(outputs[3], TrendSignal.LONG)
        self.assertIsNone(outputs[-1])

        short_signal = EmaVwapSignal(fast_period=2, slow_period=3)
        short_outputs = [
            short_signal.update(close, volume, day)
            for close, volume in (
                (1.0, 100.0),
                (1.0, 100.0),
                (1.0, 100.0),
                (1.0, 1.0),
                (8.0, 1.0),
                (2.0, 1.0),
            )
        ]
        self.assertEqual(short_outputs[-1], TrendSignal.SHORT)

    def test_stops_use_percentage_points(self) -> None:
        self.assertAlmostEqual(stop_price(100.0, 0.05, True), 99.95)
        self.assertAlmostEqual(stop_price(100.0, 0.05, False), 100.05)

    def test_equal_periods_are_rejected(self) -> None:
        config = EmaVwapDualStopTrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            fast_period=20,
            slow_period=20,
        )
        with self.assertRaisesRegex(ValueError, "fast_period"):
            EmaVwapDualStopTrend(config)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        preset = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        values = preset["strategy"]
        instrument_id = InstrumentId.from_str(values["instrument_id"])
        bar_type = BarType.from_str(values["bar_type"])
        config = EmaVwapDualStopTrendConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            fast_period=values["fast_period"],
            slow_period=values["slow_period"],
            long_stop_percent=values["long_stop_percent"],
            short_stop_percent=values["short_stop_percent"],
            order_fraction=values["order_fraction"],
            warmup_days=values["warmup_days"],
        )
        self.assertEqual(bar_type.instrument_id, instrument_id)
        self.assertLess(config.fast_period, config.slow_period)
        self.assertGreaterEqual(config.warmup_days * 24, config.slow_period)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.ema_vwap_dual_stop_trend import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
V3_CLASS = strategy_module.EmaVwapDualStopTrend
V3_CONFIG = strategy_module.EmaVwapDualStopTrendConfig
SIZING = V3_CLASS._quantity
SLUG = "ema-vwap-dual-stop-trend"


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


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.9}, {"max_total_exposure_fraction": 1.5}, {"long_stop_percent": 0.001}, {"short_stop_percent": 100.0}, {"fast_period": 20}])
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


INSTRUMENT = "BTCUSDT-PERP.BINANCE"
from nautilus_trader.model.enums import OrderSide as _Side


def _bar_stub(*, long=False, short=False, inflight=False, pending=False, signal=None,
              avg_px_open=100.0, stop_order=True, open_positions=None):
    calls = []
    orders = [SimpleNamespace(is_reduce_only=True)] if stop_order and (long or short) else []
    state = {"long": long, "short": short, "orders": orders, "pending": pending,
             "positions": ([SimpleNamespace(avg_px_open=avg_px_open, quantity=1.0)]
                           if (long or short) else []) if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), signal_bar_type="SIG",
        config=SimpleNamespace(instrument_id=INSTRUMENT, long_stop_percent=0.05,
                               short_stop_percent=0.05),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"],
                              orders_open=lambda **kw: state["orders"]),
        _exit_pending=False, _deferred_entry=None,
        _update_signal=lambda bar: signal,
        _has_inflight_orders=lambda: inflight,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda side, price: calls.append(("enter", side, price)),
        _submit_stop=lambda entry, qty, is_long: calls.append(("stop", entry, is_long)),
    )
    for name in ("_has_protective_stop", "_restore_stop", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(V3_CLASS, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type="SIG", high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_v3_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signal=TrendSignal.LONG)
    V3_CLASS.on_bar(stub, _market_bar(100.01, 99.99, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (_Side.BUY, 100.0)
    state.update(short=False, positions=[], orders=[])
    V3_CLASS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", _Side.BUY, 100.0) and stub._deferred_entry is None


def test_v3_deferred_flip_not_opened_while_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, signal=TrendSignal.SHORT)
    V3_CLASS.on_bar(stub, _market_bar(100.01, 99.99, 100.0))
    V3_CLASS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    stub2, calls2, state2 = _bar_stub(long=True, signal=TrendSignal.SHORT)
    V3_CLASS.on_bar(stub2, _market_bar(100.01, 99.99, 100.0))
    state2.update(positions=[], pending=True)
    V3_CLASS.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls + calls2 if c[0] == "enter"]


def test_v3_same_side_signal_and_inflight_do_not_trade():
    stub, calls, _ = _bar_stub(long=True, signal=TrendSignal.LONG)
    V3_CLASS.on_bar(stub, _market_bar(100.01, 99.99, 100.0))
    stub2, calls2, _ = _bar_stub(signal=TrendSignal.SHORT, inflight=True)
    V3_CLASS.on_bar(stub2, _market_bar(100.01, 99.99, 100.0))
    assert calls == [] and calls2 == []


def test_v3_restart_rebuilds_missing_stop_from_avg_px_open():
    stub, calls, _ = _bar_stub(long=True, stop_order=False, avg_px_open=100.0)
    V3_CLASS.on_bar(stub, _market_bar(100.02, 99.951, 100.0))
    assert calls == [("stop", 100.0, True)]
    stub2, calls2, _ = _bar_stub(short=True, stop_order=False, avg_px_open=100.0)
    V3_CLASS.on_bar(stub2, _market_bar(100.049, 99.9, 100.0))
    assert calls2 == [("stop", 100.0, False)]


def test_v3_restart_breached_or_unrecorded_position_is_latch_closed():
    stub, calls, state = _bar_stub(long=True, stop_order=False, avg_px_open=100.0,
                                   signal=TrendSignal.LONG)
    V3_CLASS.on_bar(stub, _market_bar(100.02, 99.95, 99.96))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    state.update(long=False, positions=[], pending=True)
    V3_CLASS.on_bar(stub, _market_bar(100.02, 99.99, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    V3_CLASS.on_bar(stub, _market_bar(100.02, 99.99, 100.0))
    assert stub._exit_pending is False and calls[-1][0] == "enter"
    stub2, calls2, _ = _bar_stub(short=True, stop_order=False, open_positions=[])
    V3_CLASS.on_bar(stub2, _market_bar(100.02, 99.99, 100.0))
    assert ("close", INSTRUMENT, True) in calls2


def test_v3_preset_maps_legacy_quantity_at_median_price():
    cfg = _preset()["strategy"]
    assert "order_quantity" not in cfg
    assert cfg["order_fraction"] == pytest.approx(1.0 * 63939.3 / (100000.0 * 1.0), abs=1e-6)
    # Venue minimums (Binance BTCUSDT-PERP: 0.001 BTC, 100 USDT) are far below the order notional.
    assert cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"] >= 100.0


if __name__ == "__main__":
    unittest.main()
