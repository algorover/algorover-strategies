from __future__ import annotations

import ast
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.dmi_dpo_guard_strategy import DmiDpoGuardStrategy
from strategies.dmi_dpo_guard_strategy import DmiDpoGuardStrategyConfig
from strategies.dmi_dpo_guard_strategy import strategy as module
from strategies.dmi_dpo_guard_strategy.strategy import DmiDpoSignalEngine
from strategies.dmi_dpo_guard_strategy.strategy import WilderRma
from strategies.dmi_dpo_guard_strategy.strategy import stop_loss_hit

PACKAGE = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
PRESET = json.loads((PACKAGE / "configs" / "default.json").read_text(encoding="utf-8"))


class IndicatorTest(unittest.TestCase):
    def test_rma_uses_sma_seed_then_wilder_updates(self) -> None:
        average = WilderRma(period=3)
        self.assertIsNone(average.update(1.0))
        self.assertIsNone(average.update(2.0))
        self.assertEqual(average.update(3.0), 2.0)
        self.assertEqual(average.update(5.0), 3.0)

    def test_non_centered_dpo_uses_lagged_moving_average(self) -> None:
        engine = DmiDpoSignalEngine(di_length=1, dpo_length=4, centered=False)
        values = [engine._update_dpo(float(value)) for value in range(1, 8)]
        self.assertEqual(values[-1], 7.0 - 2.5)

    def test_centered_dpo_uses_lagged_close(self) -> None:
        engine = DmiDpoSignalEngine(di_length=1, dpo_length=4, centered=True)
        values = [engine._update_dpo(float(value)) for value in range(1, 5)]
        self.assertEqual(values[-1], 1.0 - 2.5)


class SignalTest(unittest.TestCase):
    def test_positive_dpo_confirms_bullish_dmi_cross(self) -> None:
        engine = DmiDpoSignalEngine(di_length=1, dpo_length=1, centered=False)
        bars = [
            (10.0, 8.0, 9.0),
            (9.0, 7.0, 8.0),
            (12.0, 8.0, 11.0),
        ]
        self.assertEqual([engine.update(*bar) for bar in bars], [None, None, "LONG"])

    def test_negative_dpo_confirms_bearish_dmi_cross(self) -> None:
        engine = DmiDpoSignalEngine(di_length=1, dpo_length=1, centered=False)
        bars = [
            (10.0, 8.0, 9.0),
            (12.0, 9.0, 11.0),
            (11.0, 7.0, 8.0),
        ]
        self.assertEqual([engine.update(*bar) for bar in bars], [None, None, "SHORT"])

    def test_dpo_sign_rejects_cross(self) -> None:
        engine = DmiDpoSignalEngine(di_length=1, dpo_length=1, centered=False)
        bars = [
            (10.0, 8.0, 9.0),
            (9.0, 7.0, 8.0),
            (12.0, 8.0, 7.0),
        ]
        self.assertEqual([engine.update(*bar) for bar in bars], [None, None, None])


class StrategyContractTest(unittest.TestCase):
    def test_source_defaults_are_preserved_by_explicit_config(self) -> None:
        config = DmiDpoGuardStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(config.di_length, 34)
        self.assertEqual(config.dpo_length, 34)
        self.assertFalse(config.centered)
        self.assertEqual(config.warmup_days, 60)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        values = dict(strategy)
        config = DmiDpoGuardStrategyConfig(
            instrument_id=InstrumentId.from_str(values.pop("instrument_id")),
            bar_type=BarType.from_str(values.pop("bar_type")),
            **values,
        )
        DmiDpoGuardStrategy(config)
        self.assertEqual(str(config.instrument_id), str(config.bar_type.instrument_id))
        self.assertLessEqual(config.order_fraction, config.max_total_exposure_fraction)
        self.assertGreaterEqual(config.max_total_exposure_fraction, 2 * config.order_fraction)
        for part in [payload["backtest"], *payload["backtest"]["venue_variants"].values()]:
            for account in part["venues"].values():
                self.assertEqual(float(account["default_leverage"]), config.leverage)
                self.assertEqual(float(account["starting_balance"]), config.initial_capital)
        self.assertGreaterEqual(config.warmup_days, config.dpo_length + config.dpo_length // 2 + 1)

    def test_non_source_timeframe_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "source one-day timeframe"):
            DmiDpoGuardStrategy(
                DmiDpoGuardStrategyConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
                )
            )

    def test_package_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        import strategies.dmi_dpo_guard_strategy as package

        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if isinstance(item, type) and issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if isinstance(item, type) and issubclass(item, Strategy)]
        self.assertEqual(configs, [DmiDpoGuardStrategyConfig])
        self.assertEqual(strategies, [DmiDpoGuardStrategy])



def _config(**overrides):
    values = {"instrument_id": InstrumentId.from_str("HYPEUSDT-PERP.BINANCE"),
              "bar_type": BarType.from_str("HYPEUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
              "initial_capital": 100000.0, "order_fraction": 0.0006}
    values.update(overrides)
    return DmiDpoGuardStrategyConfig(**values)


def _sizing_strategy(**overrides):
    cfg = dict(PRESET["strategy"])
    cfg.update(overrides)
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(strategy, *, equity=None, gross=0.0, reserved=0.0, price=100.0):
    snapshot = SimpleNamespace(current_equity=equity or strategy.config.initial_capital,
                               current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with patch.object(module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = DmiDpoGuardStrategy._qty(strategy, price)
    reader.assert_called_once_with(strategy.portfolio, strategy.cache,
                                   [strategy.config.instrument_id], fallback_price=price)
    return result


def _event(capsys):
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


@pytest.mark.parametrize("leverage", [1.0, 2.0, 5.0])
def test_approved_size_is_linear_in_leverage_with_contract_multiplier(leverage, capsys):
    strategy = _sizing_strategy(leverage=leverage)
    quantity = _size(strategy)
    assert quantity == pytest.approx(100000.0 * leverage * 0.0006 / (100.0 * 2.0))
    event = _event(capsys)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == MANIFEST["slug"]
    assert event["context"]["target_notional"] == pytest.approx(100000.0 * leverage * 0.0006)


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_opening_rejected_with_existing_exposure_or_equity_loss(kind, capsys):
    strategy = _sizing_strategy()
    cfg = strategy.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    kwargs = {"position": {"gross": cap}, "reservation": {"reserved": cap}}[kind]
    assert _size(strategy, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["strategy_slug"] == MANIFEST["slug"]
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_reversal_counts_open_opposite_position_as_gross(capsys):
    strategy = _sizing_strategy()
    one_leg = 100000.0 * 0.0006
    assert _size(strategy, gross=one_leg) == pytest.approx(one_leg / 200.0)
    assert _event(capsys)["context"]["current_gross_exposure"] == one_leg


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {keyword.arg for keyword in call.keywords}


def test_stop_loss_uses_actual_average_and_bar_extreme():
    assert stop_loss_hit(True, 100.0, 101.0, 88.0, 12.0)
    assert not stop_loss_hit(True, 100.0, 130.0, 88.01, 12.0)
    assert stop_loss_hit(False, 100.0, 112.0, 99.0, 12.0)
    assert not stop_loss_hit(False, 100.0, 111.99, 70.0, 12.0)


def _price(value):
    return SimpleNamespace(as_double=lambda: value)


def _runtime(calls, *, long=True, short=False, pending=True, avg=100.0, signal=None):
    return SimpleNamespace(
        instrument=object(), id="S", _exit_pending=False,
        config=SimpleNamespace(bar_type="bar", instrument_id="TEST", stop_loss_pct=12.0),
        _update_signal=lambda bar: signal,
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: [SimpleNamespace(avg_px_open=avg)]),
        _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda i: calls.append("cancel"),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _submit_entry=Mock(),
    )


def test_stop_exit_cancels_and_closes_reduce_only_until_flat():
    calls = []
    s = _runtime(calls)
    s._risk_exit_required = lambda *a: DmiDpoGuardStrategy._risk_exit_required(s, *a)
    bar = SimpleNamespace(bar_type="bar", high=_price(101.0), low=_price(87.0), close=_price(90.0))
    DmiDpoGuardStrategy.on_bar(s, bar)
    assert calls == ["cancel", ("close", True)]
    assert s._exit_pending
    calm = SimpleNamespace(bar_type="bar", high=_price(95.0), low=_price(94.0), close=_price(94.5))
    DmiDpoGuardStrategy.on_bar(s, calm)
    assert calls == ["cancel", ("close", True), "cancel", ("close", True)]
    s.portfolio = SimpleNamespace(is_net_long=lambda i: False, is_net_short=lambda i: False)
    DmiDpoGuardStrategy.on_bar(s, calm)
    assert s._exit_pending
    s._has_pending_orders = lambda: False
    DmiDpoGuardStrategy.on_bar(s, calm)
    assert not s._exit_pending
    s._submit_entry.assert_not_called()


def test_position_without_known_average_is_closed():
    calls = []
    s = _runtime(calls, pending=False)
    s.cache = SimpleNamespace(positions_open=lambda **kw: [])
    s._risk_exit_required = lambda *a: DmiDpoGuardStrategy._risk_exit_required(s, *a)
    bar = SimpleNamespace(bar_type="bar", high=_price(101.0), low=_price(99.0), close=_price(100.0))
    DmiDpoGuardStrategy.on_bar(s, bar)
    assert calls == ["cancel", ("close", True)]


def test_reversal_closes_reduce_only_then_sizes_new_side():
    calls = []
    s = _runtime(calls, pending=False, signal="SHORT")
    s._risk_exit_required = lambda *a: False
    s._submit_entry = lambda direction, price: calls.append(("open", direction, price))
    bar = SimpleNamespace(bar_type="bar", high=_price(101.0), low=_price(99.0), close=_price(100.0))
    DmiDpoGuardStrategy.on_bar(s, bar)
    assert calls == ["cancel", ("close", True), ("open", "SHORT", 100.0)]


def test_shutdown_cancels_and_closes_reduce_only():
    calls = []
    s = SimpleNamespace(config=SimpleNamespace(instrument_id="TEST", bar_type="bar"),
                        cancel_all_orders=lambda i: calls.append("cancel"),
                        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
                        unsubscribe_bars=lambda b: calls.append("unsubscribe"))
    DmiDpoGuardStrategy.on_stop(s)
    assert calls == ["cancel", ("close", True), "unsubscribe"]


@pytest.mark.parametrize("overrides,match", [
    ({"order_fraction": 0.002}, "exposure envelope"),
    ({"stop_loss_pct": 0.05}, "stop_loss_pct"),
    ({"stop_loss_pct": 100.0}, "stop_loss_pct"),
])
def test_invalid_config_rejected(overrides, match):
    with pytest.raises(ValueError, match=match):
        DmiDpoGuardStrategy(_config(**overrides))


def test_manifest_declarations_match_preset():
    definitions = {item["name"]: item for item in MANIFEST["parameter_definitions"]}
    assert definitions.keys() == PRESET["strategy"].keys()
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    assert definitions["max_total_exposure_fraction"]["role"] == "strategy_private"
    assert definitions["max_total_exposure_fraction"]["editable"] is False
    assert definitions["order_fraction"]["constraints"]["maximum"] == PRESET["strategy"]["max_total_exposure_fraction"]
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    profile = MANIFEST["execution_profile"]
    leverage = PRESET["strategy"]["leverage"]
    assert profile["default_leverage"] == profile["required_leverage"] == leverage
    assert profile["maximum_supported_leverage"] >= leverage
    assert PRESET["strategy"]["max_equivalent_leverage"] >= leverage * PRESET["strategy"]["max_total_exposure_fraction"]
    assert {c["kind"] for c in MANIFEST["risk_controls"]} >= {
        "position_control", "risk_exit", "exception_protection", "shutdown"}
    assert "trade_size" not in PRESET["strategy"]


if __name__ == "__main__":
    unittest.main()
