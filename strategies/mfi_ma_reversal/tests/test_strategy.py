from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from strategies.mfi_ma_reversal import MfiMaReversalConfig
from strategies.mfi_ma_reversal import MfiMaReversalStrategy
from strategies.mfi_ma_reversal.strategy import MoneyFlowIndex
from strategies.mfi_ma_reversal.strategy import reversal_signal


class SourceDefaultsTest(unittest.TestCase):
    def test_explicit_config_preserves_source_defaults(self) -> None:
        config = MfiMaReversalConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL",
        )
        self.assertEqual(config.long_take_profit_pct, 1.0)
        self.assertEqual(config.short_take_profit_pct, 1.0)
        self.assertEqual(config.long_stop_loss_pct, 0.5)
        self.assertEqual(config.short_stop_loss_pct, 0.5)
        self.assertEqual(config.mfi_period, 3)
        self.assertEqual(config.overbought, 100.0)
        self.assertEqual(config.oversold, 0.0)
        self.assertEqual(config.body_ratio, 0.5)
        self.assertTrue(config.use_ma_filter)
        self.assertEqual(config.ma_period, 80)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        config = MfiMaReversalConfig(**document["strategy"])
        market = document["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days, 0)


class SourceIndicatorTest(unittest.TestCase):
    def test_mfi_uses_close_source_and_reaches_exact_extremes(self) -> None:
        indicator = MoneyFlowIndex(period=3)
        indicator.update(10.0, 2.0)
        indicator.update(11.0, 2.0)
        indicator.update(12.0, 2.0)
        self.assertEqual(indicator.value, 100.0)
        indicator.update(9.0, 2.0)
        indicator.update(8.0, 2.0)
        indicator.update(7.0, 2.0)
        self.assertEqual(indicator.value, 0.0)


class SourceSignalTest(unittest.TestCase):
    def test_previous_overbought_value_opens_long(self) -> None:
        signal = reversal_signal(
            previous_mfi=100.0,
            open_price=100.0,
            high=103.0,
            low=99.0,
            close=103.0,
            moving_average=101.0,
            overbought=100.0,
            oversold=0.0,
            body_ratio=0.5,
            use_ma_filter=True,
        )
        self.assertEqual(signal, 1)

    def test_previous_oversold_value_opens_short(self) -> None:
        signal = reversal_signal(
            previous_mfi=0.0,
            open_price=103.0,
            high=104.0,
            low=100.0,
            close=100.0,
            moving_average=101.0,
            overbought=100.0,
            oversold=0.0,
            body_ratio=0.5,
            use_ma_filter=True,
        )
        self.assertEqual(signal, -1)

    def test_body_threshold_is_strict(self) -> None:
        signal = reversal_signal(
            previous_mfi=100.0,
            open_price=100.0,
            high=103.0,
            low=99.0,
            close=102.0,
            moving_average=101.0,
            overbought=100.0,
            oversold=0.0,
            body_ratio=0.5,
            use_ma_filter=True,
        )
        self.assertEqual(signal, 0)


class PackageContractTest(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        import strategies.mfi_ma_reversal as package

        self.assertEqual(package.__all__, ["MfiMaReversalConfig", "MfiMaReversalStrategy"])

    def test_local_discovery_resolves_strategy(self) -> None:
        descriptor = resolve_strategy(
            "mfi_ma_reversal", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.config_cls, MfiMaReversalConfig)
        self.assertIs(descriptor.strategy_cls, MfiMaReversalStrategy)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from strategies.mfi_ma_reversal import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
STRATEGY_CLS = MfiMaReversalStrategy
SIZING = "_qty"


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
    one = _size(_sizing_stub(leverage=10.0, max_equivalent_leverage=50.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=20.0, max_equivalent_leverage=50.0))
    _event(capsys)
    cfg = _preset()["strategy"]
    expected = cfg["initial_capital"] * 10.0 * cfg["order_fraction"] / (100.0 * 2.0)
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


def _order(reduce_only):
    return SimpleNamespace(is_reduce_only=reduce_only)


def _stub(*, side=0, orders=None, positions=None):
    calls = []
    book = {"side": side, "orders": list(orders or []),
            "positions": positions if positions is not None else
            ([SimpleNamespace(avg_px_open=100.0)] if side else [])}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), _deferred_entry=None, _last_close=100.0,
        config=SimpleNamespace(instrument_id=INSTRUMENT),
        portfolio=SimpleNamespace(is_net_long=lambda i: book["side"] == 1,
                                  is_net_short=lambda i: book["side"] == -1),
        cache=SimpleNamespace(positions_open=lambda **kw: book["positions"],
                              orders_open=lambda **kw: book["orders"],
                              orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda target, price: calls.append(("enter", target, price)),
        _replace_protective_orders=lambda: calls.append(("protect",)),
    )
    for name in ("_current_side", "_has_pending_entry", "_submit_market_target",
                 "_ensure_protection"):
        setattr(stub, name, MethodType(getattr(STRATEGY_CLS, name), stub))
    return stub, calls, book


def test_flat_signal_opens_directly():
    stub, calls, _ = _stub()
    STRATEGY_CLS._submit_market_target(stub, 1)
    assert calls == [("enter", 1, 100.0)]


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, book = _stub(side=-1, orders=[_order(True), _order(True)])
    STRATEGY_CLS._submit_market_target(stub, 1)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (1, 100.0)
    book["side"], book["positions"], book["orders"] = 0, [], []
    STRATEGY_CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", 1, 100.0) and stub._deferred_entry is None


def test_reversal_not_opened_while_opposite_side_open_or_entry_pending():
    stub, calls, _ = _stub(side=-1)
    STRATEGY_CLS._submit_market_target(stub, 1)
    STRATEGY_CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub, calls, book = _stub(side=-1)
    STRATEGY_CLS._submit_market_target(stub, 1)
    book["side"], book["positions"], book["orders"] = 0, [], [_order(False)]
    STRATEGY_CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]


def test_no_new_entry_while_opening_order_pending():
    stub, calls, _ = _stub(orders=[_order(False)])
    STRATEGY_CLS._submit_market_target(stub, 1)
    assert calls == []


def test_restart_rebuilds_missing_protective_orders_from_average_entry():
    stub, calls, _ = _stub(side=1)
    STRATEGY_CLS._ensure_protection(stub)
    assert calls == [("protect",)]
    stub, calls, _ = _stub(side=1, orders=[_order(True)])
    STRATEGY_CLS._ensure_protection(stub)
    assert calls == []


def test_net_position_without_strategy_record_is_closed_reduce_only():
    stub, calls, _ = _stub(side=-1, positions=[])
    STRATEGY_CLS._ensure_protection(stub)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_protective_orders_use_actual_average_entry():
    submitted = []
    position = SimpleNamespace(avg_px_open=50.0, quantity=SimpleNamespace(as_double=lambda: 2.0))
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(instrument_id=INSTRUMENT, long_stop_loss_pct=0.5,
                                         long_take_profit_pct=1.0, short_stop_loss_pct=0.5,
                                         short_take_profit_pct=1.0),
        instrument=SimpleNamespace(make_qty=lambda q, round_down: q, make_price=lambda p: p),
        cache=SimpleNamespace(positions_open=lambda **kw: [position]),
        cancel_all_orders=lambda i: None, _current_side=lambda: 1,
        order_factory=SimpleNamespace(
            stop_market=lambda **kw: ("stop", kw), limit=lambda **kw: ("limit", kw)),
        submit_order=submitted.append,
    )
    STRATEGY_CLS._replace_protective_orders(stub)
    (_, stop), (_, target) = submitted
    assert stop["trigger_price"] == pytest.approx(49.75) and stop["reduce_only"] is True
    assert target["price"] == pytest.approx(50.5) and target["order_side"] == OrderSide.SELL


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return MfiMaReversalConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.001},
    {"max_total_exposure_fraction": 1.5},
    {"long_stop_loss_pct": 0.0},
    {"short_stop_loss_pct": 100.0},
    {"long_take_profit_pct": -1.0},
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
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ("long_stop_loss_pct", "short_stop_loss_pct"):
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


if __name__ == "__main__":
    unittest.main()
