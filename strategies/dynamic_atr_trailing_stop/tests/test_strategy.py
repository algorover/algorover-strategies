from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.dynamic_atr_trailing_stop as package
from algorover_backtest_core.discovery import resolve_strategy as _resolve_strategy
from strategies.dynamic_atr_trailing_stop.strategy import DynamicAtrTrailingStop
from strategies.dynamic_atr_trailing_stop.strategy import DynamicAtrTrailingStopConfig
from strategies.dynamic_atr_trailing_stop.strategy import heikin_ashi_close
from strategies.dynamic_atr_trailing_stop.strategy import trailing_stop_signal
from strategies.dynamic_atr_trailing_stop.strategy import TrailingStopSignal


def resolve_strategy(name: str):
    return _resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


class DynamicAtrTrailingStopTests(unittest.TestCase):
    def test_explicit_config_preserves_fmz_defaults(self):
        config = DynamicAtrTrailingStopConfig(
            instrument_id=InstrumentId.from_str("SOLUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("SOLUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            sensitivity=1.0,
            atr_period=10,
            use_heikin_ashi=False,
            warmup_days=12,
        )

        strategy = DynamicAtrTrailingStop(config)

        self.assertEqual(config.sensitivity, 1.0)
        self.assertEqual(config.atr_period, 10)
        self.assertFalse(config.use_heikin_ashi)
        self.assertEqual(config.order_fraction, 0.1)
        self.assertEqual(repr(strategy.atr), "AverageTrueRange(10, WILDER, True, 0.0)")

    def test_recurrence_uses_previous_stop_and_detects_crosses(self):
        initial = trailing_stop_signal(
            source=100.0,
            atr=5.0,
            sensitivity=1.0,
            previous_source=None,
            previous_stop=None,
        )
        sell = trailing_stop_signal(
            source=90.0,
            atr=5.0,
            sensitivity=1.0,
            previous_source=100.0,
            previous_stop=initial.stop,
        )
        buy = trailing_stop_signal(
            source=110.0,
            atr=5.0,
            sensitivity=1.0,
            previous_source=90.0,
            previous_stop=sell.stop,
        )

        self.assertEqual(initial.stop, 95.0)
        self.assertFalse(initial.buy)
        self.assertFalse(initial.sell)
        self.assertEqual(sell.stop, 95.0)
        self.assertTrue(sell.sell)
        self.assertFalse(sell.buy)
        self.assertEqual(buy.stop, 105.0)
        self.assertTrue(buy.buy)
        self.assertFalse(buy.sell)

    def test_heikin_ashi_close_matches_closed_bar_formula(self):
        self.assertEqual(
            heikin_ashi_close(open_price=100.0, high=120.0, low=80.0, close=110.0),
            102.5,
        )

    def test_recommended_preset_is_loadable_and_internally_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = DynamicAtrTrailingStopConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            sensitivity=strategy["sensitivity"],
            atr_period=strategy["atr_period"],
            use_heikin_ashi=strategy["use_heikin_ashi"],
            stop_loss_pct=strategy["stop_loss_pct"],
            warmup_days=strategy["warmup_days"],
        )

        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days, 0)

    def test_package_exports_and_local_discovery(self):
        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]

        self.assertEqual(configs, [DynamicAtrTrailingStopConfig])
        self.assertEqual(strategies, [DynamicAtrTrailingStop])
        resolved = resolve_strategy("dynamic_atr_trailing_stop")
        self.assertIs(resolved.strategy_cls, DynamicAtrTrailingStop)
        self.assertIs(resolved.config_cls, DynamicAtrTrailingStopConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.dynamic_atr_trailing_stop import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
V3_INSTRUMENT = "ETHUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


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
        result = DynamicAtrTrailingStop._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "dynamic-atr-trailing-stop"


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


def _bar_stub(*, long=False, short=False, pending=False, state=None,
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    store = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=V3_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: store["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _update_signal=lambda bar: state, atr=SimpleNamespace(initialized=True),
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(DynamicAtrTrailingStop, name), stub))
    return stub, calls, store


def _signal(long=False, short=False):
    return TrailingStopSignal(stop=100.0, buy=long, sell=short)


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=V3_BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, store = _bar_stub(short=True, state=_signal(long=True))
    DynamicAtrTrailingStop.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    assert calls == [("close", V3_INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0)
    store["positions"] = []
    DynamicAtrTrailingStop.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)
    assert stub._deferred_entry is None


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(short=True, state=_signal(long=True))
    DynamicAtrTrailingStop.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    DynamicAtrTrailingStop.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, store2 = _bar_stub(short=True, state=_signal(long=True))
    DynamicAtrTrailingStop.on_bar(stub2, _market_bar(102.0, 98.0, 101.0))
    store2["positions"] = []
    stub2._has_pending = lambda: True
    DynamicAtrTrailingStop.on_position_closed(stub2, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_long_stop_loss_cancels_and_closes_reduce_only_without_flip():
    stub, calls, _ = _bar_stub(long=True, state=_signal(short=True), avg_px_open=100.0)
    DynamicAtrTrailingStop.on_bar(stub, _market_bar(101.0, 90.0, 91.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_stop_uses_actual_average_entry_at_exact_boundary():
    stub, calls, _ = _bar_stub(short=True, state=_signal(), avg_px_open=100.0)
    DynamicAtrTrailingStop.on_bar(stub, _market_bar(109.99, 99.0, 104.0))
    assert calls == []
    DynamicAtrTrailingStop.on_bar(stub, _market_bar(110.0, 99.0, 104.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, state=_signal(), open_positions=[])
    DynamicAtrTrailingStop.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", V3_INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, state=_signal(long=True))
    stub._exit_pending = True
    DynamicAtrTrailingStop.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    DynamicAtrTrailingStop.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_same_side_signal_does_not_add():
    stub, calls, _ = _bar_stub(long=True, state=_signal(long=True))
    DynamicAtrTrailingStop.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def test_uninitialized_atr_does_not_enter():
    stub, calls, _ = _bar_stub(state=_signal(long=True))
    stub.atr = SimpleNamespace(initialized=False)
    DynamicAtrTrailingStop.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DynamicAtrTrailingStopConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.2},
    {"atr_period": 0},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"max_total_exposure_fraction": 1.5, "order_fraction": 0.1},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DynamicAtrTrailingStop(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DynamicAtrTrailingStop(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.1)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
