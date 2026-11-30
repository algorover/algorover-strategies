from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy as _resolve_strategy
from strategies.dynamic_atr_ema_crossover import DynamicAtrEmaCrossoverConfig
from strategies.dynamic_atr_ema_crossover import DynamicAtrEmaCrossoverStrategy
from strategies.dynamic_atr_ema_crossover.strategy import PineAtr
from strategies.dynamic_atr_ema_crossover.strategy import PineEma
from strategies.dynamic_atr_ema_crossover.strategy import crossover_signal
from strategies.dynamic_atr_ema_crossover.strategy import exit_prices


def resolve_strategy(name: str):
    return _resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


class SourceDefaultsTest(unittest.TestCase):
    def test_explicit_config_preserves_fmz_defaults(self) -> None:
        config = DynamicAtrEmaCrossoverConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
        )
        self.assertEqual(config.short_ema_period, 9)
        self.assertEqual(config.long_ema_period, 21)
        self.assertEqual(config.atr_period, 14)
        self.assertEqual(config.take_profit_atr_multiplier, 2.0)
        self.assertEqual(config.stop_loss_atr_multiplier, 1.0)


class IndicatorAndSignalTest(unittest.TestCase):
    def test_ema_uses_recursive_pine_update(self) -> None:
        indicator = PineEma(period=3)
        indicator.update(10.0)
        self.assertEqual(indicator.value, 10.0)
        indicator.update(14.0)
        self.assertEqual(indicator.value, 12.0)
        indicator.update(12.0)
        self.assertEqual(indicator.value, 12.0)

    def test_atr_seeds_with_average_then_uses_wilder_smoothing(self) -> None:
        indicator = PineAtr(period=3)
        indicator.update(11.0, 9.0, 10.0)
        indicator.update(13.0, 10.0, 12.0)
        self.assertFalse(indicator.initialized)
        indicator.update(14.0, 11.0, 13.0)
        self.assertAlmostEqual(indicator.value or 0.0, 8.0 / 3.0)
        indicator.update(17.0, 13.0, 16.0)
        self.assertAlmostEqual(indicator.value or 0.0, 28.0 / 9.0)

    def test_crosses_preserve_long_and_short_direction(self) -> None:
        self.assertEqual(
            crossover_signal(
                previous_short=10.0,
                previous_long=11.0,
                current_short=12.0,
                current_long=11.5,
            ),
            1,
        )
        self.assertEqual(
            crossover_signal(
                previous_short=12.0,
                previous_long=11.0,
                current_short=10.0,
                current_long=10.5,
            ),
            -1,
        )

    def test_exit_prices_are_anchored_to_signal_close(self) -> None:
        self.assertEqual(
            exit_prices(
                direction=1,
                close=100.0,
                atr=5.0,
                take_profit_multiplier=2.0,
                stop_loss_multiplier=1.0,
            ),
            (110.0, 95.0),
        )
        self.assertEqual(
            exit_prices(
                direction=-1,
                close=100.0,
                atr=5.0,
                take_profit_multiplier=2.0,
                stop_loss_multiplier=1.0,
            ),
            (90.0, 105.0),
        )


class PackageContractTest(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        import strategies.dynamic_atr_ema_crossover as package

        self.assertEqual(
            package.__all__,
            ["DynamicAtrEmaCrossoverConfig", "DynamicAtrEmaCrossoverStrategy"],
        )

    def test_local_discovery_resolves_strategy(self) -> None:
        descriptor = resolve_strategy("dynamic_atr_ema_crossover")
        self.assertIs(descriptor.config_cls, DynamicAtrEmaCrossoverConfig)
        self.assertIs(descriptor.strategy_cls, DynamicAtrEmaCrossoverStrategy)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        strategy = document["strategy"]
        config = DynamicAtrEmaCrossoverConfig(**strategy)
        market = document["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.short_ema_period, config.long_ema_period)
        self.assertGreaterEqual(config.warmup_days, config.long_ema_period)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.dynamic_atr_ema_crossover import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
V3_INSTRUMENT = "ETHUSDT-PERP.BINANCE"
V3_BAR = "ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"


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
        result = DynamicAtrEmaCrossoverStrategy._qty(stub, 100.0)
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
    assert event["strategy_slug"] == "dynamic-atr-ema-crossover"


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
from strategies.dynamic_atr_ema_crossover.strategy import PositionSide  # noqa: E402,F401
from nautilus_trader.model.data import BarType  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402


@pytest.fixture(autouse=True)
def _contingent_orders_recorder(monkeypatch):
    """EP-299: the strategy submits brackets/OCO pairs through contingent_orders(self), which these stubs
    cannot host; record the order list it would build on the stub's submit_order_list instead."""
    import strategies.dynamic_atr_ema_crossover.strategy as strategy_module

    class Recorder:
        def __init__(self, strategy):
            self.strategy = strategy

        def submit_bracket(self, **kwargs):
            order_list = self.strategy.order_factory.bracket(**kwargs)
            self.strategy.submit_order_list(order_list)
            return order_list

        def submit_oco(self, order_list):
            self.strategy.submit_order_list(order_list)

    monkeypatch.setattr(strategy_module, "contingent_orders", Recorder)


def _bar_stub(*, side=0, inflight=False, orders=True, signal=0, atr=5.0):
    calls = []
    store = {"positions": [object()] if side else [], "orders": orders}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT),
        short_ema=PineEma(2), long_ema=PineEma(3), atr=SimpleNamespace(update=lambda h, l, c: None, value=atr),
        portfolio=SimpleNamespace(is_net_long=lambda i: side == 1, is_net_short=lambda i: side == -1),
        cache=SimpleNamespace(positions_open=lambda **kw: store["positions"],
                              orders_inflight=lambda **kw: [object()] if inflight else []),
        _exit_pending=False, _deferred_entry=None,
        _has_any_orders=lambda: store["orders"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_bracket=lambda direction, close, atr: calls.append(("bracket", direction, close, atr)),
    )
    for name in ("_latch_exit", "_is_flat", "_try_deferred_entry", "_current_side"):
        setattr(stub, name, MethodType(getattr(DynamicAtrEmaCrossoverStrategy, name), stub))
    return stub, calls, store, signal


def _run(stub, signal, close=100.0):
    bar = SimpleNamespace(high=SimpleNamespace(as_double=lambda: close + 1),
                          low=SimpleNamespace(as_double=lambda: close - 1),
                          close=SimpleNamespace(as_double=lambda: close))
    with patch.object(strategy_module, "crossover_signal", return_value=signal):
        DynamicAtrEmaCrossoverStrategy._process_bar(stub, bar, allow_orders=True)


def _closed_event():
    return SimpleNamespace(instrument_id=V3_INSTRUMENT)


def test_reversal_cancels_bracket_closes_and_opens_only_when_flat_without_orders():
    stub, calls, store, _ = _bar_stub(side=-1, signal=1)
    _run(stub, 1)
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    DynamicAtrEmaCrossoverStrategy.on_position_closed(stub, _closed_event())
    assert not [c for c in calls if c[0] == "bracket"]
    store["positions"] = []
    DynamicAtrEmaCrossoverStrategy.on_position_closed(stub, _closed_event())
    assert not [c for c in calls if c[0] == "bracket"]
    store["orders"] = False
    DynamicAtrEmaCrossoverStrategy.on_order_canceled(stub, _closed_event())
    assert calls[-1] == ("bracket", 1, 100.0, 5.0) and stub._deferred_entry is None


def test_flat_cross_submits_bracket_and_same_side_does_not_add():
    stub, calls, _, _ = _bar_stub(orders=False)
    _run(stub, -1)
    assert calls == [("cancel", V3_INSTRUMENT), ("bracket", -1, 100.0, 5.0)]
    stub2, calls2, _, _ = _bar_stub(side=1)
    _run(stub2, 1)
    stub3, calls3, _, _ = _bar_stub(orders=False, inflight=True)
    _run(stub3, 1)
    assert calls2 == [] and calls3 == []


def test_position_without_bracket_children_is_closed_and_latched():
    stub, calls, store, _ = _bar_stub(side=1, orders=False)
    _run(stub, 0)
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True
    stub2, calls2, store2, _ = _bar_stub(orders=True)
    stub2._exit_pending = True
    _run(stub2, 1)
    assert stub2._exit_pending is True and not [c for c in calls2 if c[0] == "bracket"]
    store2["orders"] = False
    _run(stub2, 1)
    assert stub2._exit_pending is False and calls2[-1] == ("bracket", 1, 100.0, 5.0)


def test_bracket_uses_managed_quantity_and_skips_on_rejection():
    lists = []
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, take_profit_atr_multiplier=2.0,
                               stop_loss_atr_multiplier=1.0),
        instrument=SimpleNamespace(make_price=lambda raw: raw),
        _qty=lambda price: 3.0,
        order_factory=SimpleNamespace(bracket=lambda **kw: kw),
        submit_order_list=lists.append, log=SimpleNamespace(warning=lambda msg: None),
    )
    DynamicAtrEmaCrossoverStrategy._submit_bracket(stub, 1, 100.0, 5.0)
    assert lists[0]["quantity"] == 3.0
    assert lists[0]["sl_trigger_price"] == 95.0 and lists[0]["tp_price"] == 110.0
    stub._qty = lambda price: None
    DynamicAtrEmaCrossoverStrategy._submit_bracket(stub, 1, 100.0, 5.0)
    assert len(lists) == 1


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DynamicAtrEmaCrossoverConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.003},
    {"stop_loss_atr_multiplier": 0.05},
    {"max_total_exposure_fraction": 1.5},
    {"short_ema_period": 18},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DynamicAtrEmaCrossoverStrategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DynamicAtrEmaCrossoverStrategy(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_atr_multiplier"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
