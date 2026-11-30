import inspect
import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.rsi_macd_dynamic_trend as package
from strategies.rsi_macd_dynamic_trend import (
    RsiMacdDynamicTrend,
    RsiMacdDynamicTrendConfig,
)
from strategies.rsi_macd_dynamic_trend.strategy import _signal_state


class RsiMacdDynamicTrendTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = RsiMacdDynamicTrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"
            ),
            rsi_length=14,
            rsi_overbought=80.0,
            rsi_oversold=20.0,
            macd_fast_length=12,
            macd_slow_length=26,
            macd_signal_length=9,
            initial_capital=100000.0,
            order_fraction=0.03,
        )
        strategy = RsiMacdDynamicTrend(config)
        self.assertEqual(strategy.config.rsi_length, 14)
        self.assertEqual(strategy.config.order_fraction, 0.03)

    def test_signal_direction_matches_source(self) -> None:
        self.assertEqual(_signal_state(79.0, 2.0, 1.0, 80.0, 20.0), (True, False))
        self.assertEqual(_signal_state(21.0, -2.0, -1.0, 80.0, 20.0), (False, True))
        self.assertEqual(_signal_state(80.0, 2.0, 1.0, 80.0, 20.0), (False, False))
        self.assertEqual(_signal_state(20.0, -2.0, -1.0, 80.0, 20.0), (False, False))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = RsiMacdDynamicTrendConfig(**strategy_values)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))
        self.assertFalse(payload["backtest"]["download"])

    def test_package_exports_exactly_one_concrete_pair(self) -> None:
        exported = [getattr(package, name) for name in package.__all__]
        config_types = [
            value
            for value in exported
            if inspect.isclass(value)
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        strategy_types = [
            value
            for value in exported
            if inspect.isclass(value)
            and issubclass(value, Strategy)
            and value is not Strategy
        ]
        self.assertEqual(config_types, [RsiMacdDynamicTrendConfig])
        self.assertEqual(strategy_types, [RsiMacdDynamicTrend])



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from strategies.rsi_macd_dynamic_trend import strategy as strategy_module  # noqa: E402

PACKAGE = _Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
Cls = strategy_module.RsiMacdDynamicTrend
CfgCls = strategy_module.RsiMacdDynamicTrendConfig


def _preset() -> dict:
    return _json.loads((PACKAGE / "configs/default.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *args, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = Cls._quantity(stub, 100.0, *args)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    base = _preset()["strategy"]
    one = _size(_sizing_stub(initial_capital=10000.0, leverage=1.0, max_equivalent_leverage=4.0))
    event = _event(capsys)
    two = _size(_sizing_stub(initial_capital=10000.0, leverage=2.0, max_equivalent_leverage=4.0))
    _event(capsys)
    expected = 10000.0 * base["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2.0 * expected, abs=0.01)
    assert float(two) > float(one)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "rsi-macd-dynamic-trend"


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


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return CfgCls(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Cls(_config())
    manifest = _json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert 0 < strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.05},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"rsi_oversold": 80.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Cls(_config(**overrides))


def test_legacy_notional_fraction_maps_to_leverage_times_order_fraction():
    cfg = _preset()["strategy"]
    assert cfg["leverage"] * cfg["order_fraction"] == pytest.approx(0.03)


def _flow_stub(*, side=0, pending=False, signals=(False, False), avg=100.0, positions=None):
    calls = []
    st = {"side": side, "pending": pending,
          "positions": ([SimpleNamespace(avg_px_open=avg)] if side else []) if positions is None else positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type="BT", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: st["side"] > 0,
                                  is_net_short=lambda i: st["side"] < 0,
                                  is_flat=lambda i: st["side"] == 0),
        cache=SimpleNamespace(positions_open=lambda **kw: st["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _advance=lambda bar: signals,
        _has_pending_orders=lambda: st["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_target", "_latch_exit", "_stop_required"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    return stub, calls, st


def _bar(high, low, close):
    return SimpleNamespace(bar_type="BT", high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_reversal_closes_first_and_opens_only_after_flat():
    stub, calls, st = _flow_stub(side=-1, signals=(True, False))
    Cls.on_bar(stub, _bar(102.0, 98.0, 101.0))
    assert calls == [("close", INSTRUMENT, True)]
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]  # still short: no entry
    Cls.on_bar(stub, _bar(102.0, 98.0, 101.0))
    st.update(side=0, positions=[])
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)


def test_flat_signal_opens_and_same_side_does_not_add():
    stub, calls, _ = _flow_stub(signals=(True, False))
    Cls.on_bar(stub, _bar(102.0, 98.0, 101.0))
    assert calls == [("enter", OrderSide.BUY, 101.0)]
    stub2, calls2, _ = _flow_stub(side=1, signals=(True, False))
    Cls.on_bar(stub2, _bar(102.0, 98.0, 101.0))
    assert calls2 == []


def test_stop_loss_latches_reduce_only_exit_until_flat():
    stub, calls, st = _flow_stub(side=1, signals=(False, True), avg=100.0)
    Cls.on_bar(stub, _bar(101.0, 90.01, 95.0))
    assert calls == [("close", INSTRUMENT, True)]  # source reversal close, deferred short
    stub, calls, st = _flow_stub(side=1, signals=(False, True), avg=100.0)
    Cls.on_bar(stub, _bar(101.0, 90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None
    st.update(side=0, positions=[], pending=True)
    Cls.on_bar(stub, _bar(101.0, 90.0, 95.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    st["pending"] = False
    Cls.on_bar(stub, _bar(101.0, 90.0, 95.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.SELL, 95.0)


def test_short_stop_and_restart_without_average_entry():
    stub, calls, _ = _flow_stub(side=-1, avg=100.0)
    Cls.on_bar(stub, _bar(109.99, 99.0, 105.0))
    assert calls == []
    Cls.on_bar(stub, _bar(110.0, 99.0, 105.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    stub, calls, _ = _flow_stub(side=1, positions=[])
    Cls.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
