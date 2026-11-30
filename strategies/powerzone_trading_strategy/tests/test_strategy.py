import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from pathlib import Path as _StrategiesPath
from strategies.powerzone_trading_strategy.strategy import PowerZoneBar
from strategies.powerzone_trading_strategy.strategy import PowerZoneDirection
from strategies.powerzone_trading_strategy.strategy import PowerZoneSignal
from strategies.powerzone_trading_strategy.strategy import PowerZoneTradingStrategy
from strategies.powerzone_trading_strategy.strategy import PowerZoneTradingStrategyConfig
from strategies.powerzone_trading_strategy.strategy import detect_powerzone
from strategies.powerzone_trading_strategy.strategy import exit_prices


class PowerZoneSignalTest(unittest.TestCase):
    def test_source_defaults_and_long_prices(self) -> None:
        bars = [
            PowerZoneBar(100.0, 102.0, 94.0, 96.0),
            PowerZoneBar(96.0, 99.0, 95.0, 98.0),
            PowerZoneBar(98.0, 101.0, 97.0, 100.0),
            PowerZoneBar(100.0, 103.0, 99.0, 102.0),
            PowerZoneBar(102.0, 105.0, 101.0, 104.0),
            PowerZoneBar(104.0, 107.0, 103.0, 106.0),
            PowerZoneBar(106.0, 108.0, 105.0, 107.0),
        ]

        signal = detect_powerzone(bars, periods=5, threshold=0.0, use_wicks=False)

        self.assertEqual(
            signal,
            PowerZoneSignal(PowerZoneDirection.LONG, zone_high=100.0, zone_low=94.0),
        )
        self.assertEqual(exit_prices(signal, 107.0, 1.5, 1.0), (88.0, 116.0))

    def test_bearish_wick_zone_and_prices(self) -> None:
        bars = [
            PowerZoneBar(100.0, 106.0, 98.0, 104.0),
            PowerZoneBar(104.0, 105.0, 101.0, 102.0),
            PowerZoneBar(102.0, 103.0, 99.0, 100.0),
            PowerZoneBar(100.0, 101.0, 97.0, 98.0),
            PowerZoneBar(98.0, 99.0, 95.0, 96.0),
            PowerZoneBar(96.0, 97.0, 93.0, 94.0),
            PowerZoneBar(94.0, 95.0, 92.0, 93.0),
        ]

        signal = detect_powerzone(bars, periods=5, threshold=2.0, use_wicks=True)

        self.assertEqual(
            signal,
            PowerZoneSignal(PowerZoneDirection.SHORT, zone_high=106.0, zone_low=98.0),
        )
        self.assertEqual(exit_prices(signal, 93.0, 1.5, 1.0), (114.0, 81.0))

    def test_requires_every_sequence_candle_and_breakout(self) -> None:
        bars = [
            PowerZoneBar(100.0, 102.0, 94.0, 96.0),
            PowerZoneBar(96.0, 99.0, 95.0, 98.0),
            PowerZoneBar(98.0, 101.0, 97.0, 100.0),
            PowerZoneBar(100.0, 103.0, 99.0, 102.0),
            PowerZoneBar(103.0, 104.0, 100.0, 102.0),
            PowerZoneBar(102.0, 105.0, 101.0, 104.0),
            PowerZoneBar(104.0, 105.0, 99.0, 100.0),
        ]

        self.assertIsNone(detect_powerzone(bars, 5, 0.0, False))


class PowerZonePackageTest(unittest.TestCase):
    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = PowerZoneTradingStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            periods=strategy["periods"],
            threshold=strategy["threshold"],
            use_wicks=strategy["use_wicks"],
            take_profit_factor=strategy["take_profit_factor"],
            stop_loss_factor=strategy["stop_loss_factor"],
            order_fraction=strategy["order_fraction"],
            warmup_days=strategy["warmup_days"],
        )

        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreaterEqual(config.warmup_days, config.periods + 2)
        self.assertGreater(config.order_fraction, 0.0)

    def test_discovery_resolves_the_package(self) -> None:
        descriptor = resolve_strategy("powerzone_trading_strategy", strategies_root=_StrategiesPath(__file__).resolve().parents[2])

        self.assertIs(descriptor.strategy_cls, PowerZoneTradingStrategy)
        self.assertIs(descriptor.config_cls, PowerZoneTradingStrategyConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402,F401
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide as _OrderSide  # noqa: E402,F401
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from strategies.powerzone_trading_strategy import strategy as strategy_module  # noqa: E402
from strategies.powerzone_trading_strategy.strategy import PowerZoneTradingStrategy as _V3Strategy  # noqa: E402
from strategies.powerzone_trading_strategy.strategy import PowerZoneTradingStrategyConfig as _V3Config  # noqa: E402


@pytest.fixture(autouse=True)
def _contingent_orders_recorder(monkeypatch):
    """EP-299: the strategy submits brackets/OCO pairs through contingent_orders(self), which these stubs
    cannot host; record the order list it would build on the stub's submit_order_list instead."""
    import strategies.powerzone_trading_strategy.strategy as strategy_module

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

PACKAGE = _Path(__file__).resolve().parents[1]


def _preset() -> dict:
    return _json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return _json.loads((PACKAGE / "marketplace.json").read_text())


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
        result = _V3Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _manifest()["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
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


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return _V3Config(**cfg)


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _V3Strategy(_v3_config())
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = _manifest()
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.639)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.1}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"threshold": -1.0}, {"stop_loss_factor": 0.05}])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _V3Strategy(_v3_config(**overrides))


INSTRUMENT_ID = _InstrumentId.from_str(_preset()["strategy"]["instrument_id"])
BAR = _BarType.from_str(_preset()["strategy"]["bar_type"])


def _market_bar():
    return SimpleNamespace(bar_type=BAR, close=SimpleNamespace(as_double=lambda: 100.0))


def _bar_stub(*, long=False, pending=False, protected=True, bars=7):
    calls = []
    stub = SimpleNamespace(
        id="S-1", instrument=object(), bars=[None] * bars,
        config=SimpleNamespace(instrument_id=INSTRUMENT_ID, bar_type=BAR, periods=5, threshold=0.0,
                               use_wicks=False),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: False),
        _exit_pending=False,
        _append_bar=lambda bar: None,
        _protected=lambda: protected,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    stub._latch_exit = MethodType(_V3Strategy._latch_exit, stub)
    return stub, calls


def test_v3_protected_position_is_held_without_new_entry():
    stub, calls = _bar_stub(long=True, protected=True)
    _V3Strategy.on_bar(stub, _market_bar())
    assert calls == []


def test_v3_restart_without_stop_order_closes_through_latch():
    stub, calls = _bar_stub(long=True, protected=False, bars=0)
    _V3Strategy.on_bar(stub, _market_bar())
    assert calls == [("cancel", INSTRUMENT_ID), ("close", INSTRUMENT_ID, True)]
    assert stub._exit_pending is True


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls = _bar_stub(pending=True)
    stub._exit_pending = True
    with patch.object(strategy_module, "detect_powerzone", return_value=None) as detect:
        _V3Strategy.on_bar(stub, _market_bar())
        assert stub._exit_pending is True and not detect.called
        stub._has_pending = lambda: False
        _V3Strategy.on_bar(stub, _market_bar())
        assert stub._exit_pending is False and detect.called


def test_v3_protection_requires_reduce_only_stop_order():
    from nautilus_trader.model.enums import OrderType

    def stub_with(orders):
        return SimpleNamespace(
            id="S-1", config=SimpleNamespace(instrument_id=INSTRUMENT_ID),
            cache=SimpleNamespace(orders_open=lambda **kw: orders, orders_inflight=lambda **kw: []),
        )

    stop = SimpleNamespace(is_reduce_only=True, order_type=OrderType.STOP_MARKET)
    target = SimpleNamespace(is_reduce_only=True, order_type=OrderType.LIMIT)
    assert _V3Strategy._protected(stub_with([stop, target]))
    assert not _V3Strategy._protected(stub_with([target]))


def test_v3_bracket_entry_goes_through_sizing_and_children_are_reduce_only():
    captured = {}
    stub = SimpleNamespace(
        instrument=SimpleNamespace(make_price=lambda value: value),
        config=SimpleNamespace(instrument_id=INSTRUMENT_ID, take_profit_factor=1.5, stop_loss_factor=1.0),
        _qty=lambda price: captured.setdefault("sized_at", price) and 0.5,
        order_factory=SimpleNamespace(bracket=lambda **kw: captured.update(kw) or "list"),
        submit_order_list=lambda order_list: captured.setdefault("submitted", order_list),
        log=SimpleNamespace(warning=lambda message: None),
    )
    signal = strategy_module.PowerZoneSignal(strategy_module.PowerZoneDirection.LONG, 105.0, 95.0)
    _V3Strategy._submit_bracket(stub, signal, 110.0)
    assert captured["sized_at"] == 110.0 and captured["quantity"] == 0.5
    assert captured["submitted"] == "list"
    assert captured["sl_trigger_price"] == 85.0 and captured["tp_price"] == 125.0


if __name__ == "__main__":
    unittest.main()
