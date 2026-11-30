from __future__ import annotations

import ast
import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import MethodType
from types import SimpleNamespace
from unittest.mock import Mock
from unittest.mock import patch

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.dmi_threshold_reversal import DmiThresholdReversal
from strategies.dmi_threshold_reversal import DmiThresholdReversalConfig
from strategies.dmi_threshold_reversal import strategy as module
from strategies.dmi_threshold_reversal.strategy import DmiSignalEngine
from strategies.dmi_threshold_reversal.strategy import PineDmi
from strategies.dmi_threshold_reversal.strategy import stop_loss_hit


PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "SOLUSDT-PERP.BINANCE"
BAR = "SOLUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"


class PineDmiTest(unittest.TestCase):
    def test_falling_bars_produce_dominant_minus_di(self) -> None:
        dmi = PineDmi(di_period=11, adx_period=11)
        values = None
        for index in range(12):
            values = dmi.update(101.0 - index, 99.0 - index, 100.0 - index)
        self.assertIsNotNone(values)
        plus_di, minus_di, _ = values  # type: ignore[misc]
        self.assertLess(plus_di, 10.0)
        self.assertGreater(minus_di, 40.0)


class DmiSignalEngineTest(unittest.TestCase):
    def test_source_buy_condition_is_contrarian_long(self) -> None:
        engine = DmiSignalEngine(di_length=11, adx_smoothing=11)
        signal = None
        for index in range(12):
            signal = engine.update(101.0 - index, 99.0 - index, 100.0 - index)
        self.assertEqual(signal, "LONG")

    def test_source_sell_condition_is_contrarian_short(self) -> None:
        engine = DmiSignalEngine(di_length=11, adx_smoothing=11)
        signal = None
        for index in range(12):
            signal = engine.update(101.0 + index, 99.0 + index, 100.0 + index)
        self.assertEqual(signal, "SHORT")

    def test_strict_thresholds_do_not_emit_at_boundaries(self) -> None:
        engine = DmiSignalEngine(di_length=11, adx_smoothing=11)
        engine.dmi.update = lambda high, low, close: (10.0, 40.0, None)  # type: ignore[method-assign]
        self.assertIsNone(engine.update(1.0, 1.0, 1.0))


class StrategyContractTest(unittest.TestCase):
    def test_source_defaults_are_preserved(self) -> None:
        config = DmiThresholdReversalConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
        )
        self.assertEqual(config.adx_smoothing, 11)
        self.assertEqual(config.di_length, 11)
        self.assertEqual(config.warmup_days, 1)
        self.assertFalse(hasattr(config, "trade_size"))

    def test_non_source_timeframe_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "source one-minute timeframe"):
            DmiThresholdReversal(
                DmiThresholdReversalConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"),
                )
            )

    def test_package_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        import strategies.dmi_threshold_reversal as package

        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if isinstance(item, type) and issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if isinstance(item, type) and issubclass(item, Strategy)]
        self.assertEqual(configs, [DmiThresholdReversalConfig])
        self.assertEqual(strategies, [DmiThresholdReversal])



def _config(**overrides):
    values = {
        "instrument_id": InstrumentId.from_str(INSTRUMENT),
        "bar_type": BarType.from_str(BAR),
    }
    values.update(overrides)
    return DmiThresholdReversalConfig(**values)


def _sizing_stub(**config):
    preset = json.loads((PACKAGE / "configs" / "default.json").read_text())["strategy"]
    preset.update(config)
    return SimpleNamespace(
        config=SimpleNamespace(**preset),
        portfolio=object(),
        cache=object(),
        instrument=SimpleNamespace(
            multiplier=2.0,
            min_quantity=0.01,
            min_notional=1.0,
            make_qty=lambda raw, round_down: int(raw * 100) / 100,
        ),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, price=100.0):
    snapshot = SimpleNamespace(
        current_equity=stub.config.initial_capital if equity is None else equity,
        current_gross_exposure=gross,
        reserved_open_order_exposure=reserved,
    )
    output = io.StringIO()
    with patch.object(module, "account_exposure_snapshot", return_value=snapshot) as reader:
        with redirect_stdout(output):
            quantity = DmiThresholdReversal._quantity(stub, price)
    reader.assert_called_once_with(
        stub.portfolio, stub.cache, [stub.config.instrument_id], fallback_price=price,
    )
    lines = [line for line in output.getvalue().splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return quantity, json.loads(lines[0].removeprefix("EDGE_EVENT "))


class ManagedSizingTest(unittest.TestCase):
    def test_approval_is_linear_in_leverage_with_contract_multiplier(self) -> None:
        base, event = _size(_sizing_stub(order_fraction=0.001, max_total_exposure_fraction=0.002))
        # 100000 * 1 * 0.001 = 100 notional; price 100 * multiplier 2 -> 0.5 contracts.
        self.assertAlmostEqual(base, 0.5)
        self.assertEqual(event["event"], "order_sizing.approved")
        self.assertEqual(event["strategy_slug"], "dmi-threshold-reversal")
        doubled, _ = _size(_sizing_stub(
            leverage=2.0, order_fraction=0.001, max_total_exposure_fraction=0.002,
            max_equivalent_leverage=2.0,
        ))
        self.assertAlmostEqual(doubled, 2 * base)

    def _assert_exposure_rejection(self, **snapshot) -> None:
        quantity, event = _size(_sizing_stub(), **snapshot)
        self.assertIsNone(quantity)
        self.assertEqual(event["event"], "order_sizing.rejected")
        self.assertEqual(event["error"]["code"], "order_sizing_exposure_limit_exceeded")
        self.assertEqual(event["error"]["effect"], "known_no_effect")
        self.assertIs(event["error"]["retry_safe"], False)
        self.assertEqual(event["error"]["recovery"], "correct_input")

    def test_existing_position_rejects_second_opening(self) -> None:
        cfg = _sizing_stub().config
        self._assert_exposure_rejection(
            gross=cfg.initial_capital * cfg.max_equivalent_leverage,
        )

    def test_reserved_opening_order_rejects_second_opening(self) -> None:
        cfg = _sizing_stub().config
        self._assert_exposure_rejection(
            reserved=cfg.initial_capital * cfg.max_equivalent_leverage,
        )

    def test_drawdown_still_approves_opening(self) -> None:
        cfg = _sizing_stub().config
        quantity, event = _size(
            _sizing_stub(),
            equity=cfg.initial_capital * cfg.order_fraction / (2 * cfg.max_total_exposure_fraction),
        )
        self.assertIsNotNone(quantity)
        self.assertEqual(event["event"], "order_sizing.approved")

    def test_every_sizing_call_passes_explicit_exposure_snapshot(self) -> None:
        tree = ast.parse((PACKAGE / "strategy.py").read_text())
        calls = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "capital_fraction_decision"
        ]
        self.assertTrue(calls)
        required = {
            "current_equity", "current_gross_exposure",
            "reserved_open_order_exposure", "max_equivalent_leverage",
        }
        for call in calls:
            self.assertLessEqual(required, {keyword.arg for keyword in call.keywords})


def _bar(close: float):
    price = SimpleNamespace(as_double=lambda: close)
    return SimpleNamespace(bar_type="BAR", high=price, low=price, close=price)


def _flow_stub(*, long=False, short=False, pending=False, avg_px=100.0, direction=None):
    state = {"long": long, "short": short, "pending": pending}
    calls: list = []
    stub = SimpleNamespace(
        id="strategy",
        instrument=object(),
        config=SimpleNamespace(instrument_id="TEST", bar_type="BAR", stop_loss_pct=5.0),
        portfolio=SimpleNamespace(
            is_net_long=lambda instrument: state["long"],
            is_net_short=lambda instrument: state["short"],
            is_flat=lambda instrument: not (state["long"] or state["short"]),
        ),
        cache=SimpleNamespace(
            positions_open=lambda **kw: [SimpleNamespace(avg_px_open=avg_px)]
            if state["long"] or state["short"] else [],
        ),
        _exit_pending=False,
        _pending_entry=None,
        _last_price=None,
        _update_signal=Mock(return_value=direction),
        _has_pending_orders=lambda: state["pending"],
        cancel_all_orders=lambda instrument: calls.append(("cancel", instrument)),
        close_all_positions=lambda instrument, reduce_only: calls.append(("close", instrument, reduce_only)),
        _submit_entry=lambda direction, price: calls.append(("enter", direction, price)),
    )
    for name in ("_stop_loss_required", "_run_risk_exit", "_enter_deferred_reversal"):
        setattr(stub, name, MethodType(getattr(DmiThresholdReversal, name), stub))
    return stub, state, calls


class RiskExitTest(unittest.TestCase):
    def test_stop_price_uses_actual_fill_and_side(self) -> None:
        self.assertTrue(stop_loss_hit("LONG", 100.0, 95.0, 5.0))
        self.assertFalse(stop_loss_hit("LONG", 100.0, 95.01, 5.0))
        self.assertTrue(stop_loss_hit("SHORT", 100.0, 105.0, 5.0))
        self.assertFalse(stop_loss_hit("SHORT", 100.0, 104.99, 5.0))

    def test_stop_cancels_then_closes_reduce_only_and_latches_until_flat(self) -> None:
        stub, state, calls = _flow_stub(long=True, avg_px=100.0, direction="LONG")
        DmiThresholdReversal.on_bar(stub, _bar(94.0))
        self.assertEqual(calls, [("cancel", "TEST"), ("close", "TEST", True)])
        self.assertTrue(stub._exit_pending)
        # Price recovers but the latch keeps closing; a signal cannot re-enter.
        calls.clear()
        state["pending"] = True
        DmiThresholdReversal.on_bar(stub, _bar(101.0))
        self.assertEqual(calls, [("cancel", "TEST")])
        calls.clear()
        state["pending"] = False
        DmiThresholdReversal.on_bar(stub, _bar(101.0))
        self.assertEqual(calls, [("cancel", "TEST"), ("close", "TEST", True)])
        calls.clear()
        state["long"] = False
        DmiThresholdReversal.on_bar(stub, _bar(101.0))
        self.assertFalse(stub._exit_pending)
        self.assertNotIn("enter", [call[0] for call in calls])

    def test_reversal_closes_first_and_enters_only_once_flat(self) -> None:
        stub, state, calls = _flow_stub(long=True, avg_px=100.0, direction="SHORT")
        DmiThresholdReversal.on_bar(stub, _bar(101.0))
        self.assertEqual(calls, [("cancel", "TEST"), ("close", "TEST", True)])
        self.assertEqual(stub._pending_entry, "SHORT")
        calls.clear()
        stub._enter_deferred_reversal()  # still long: no opening order
        self.assertEqual(calls, [])
        state["long"] = False
        DmiThresholdReversal.on_position_closed(stub, SimpleNamespace(instrument_id="TEST"))
        self.assertEqual(calls, [("enter", "SHORT", 101.0)])
        self.assertIsNone(stub._pending_entry)

    def test_stop_discards_deferred_reversal(self) -> None:
        stub, state, calls = _flow_stub(long=True, avg_px=100.0)
        stub._pending_entry = "SHORT"
        DmiThresholdReversal.on_bar(stub, _bar(90.0))
        self.assertIsNone(stub._pending_entry)
        state["long"] = False
        DmiThresholdReversal.on_position_closed(stub, SimpleNamespace(instrument_id="TEST"))
        self.assertNotIn("enter", [call[0] for call in calls])

    def test_flat_signal_enters_with_managed_sizing(self) -> None:
        stub, _, calls = _flow_stub(direction="LONG")
        DmiThresholdReversal.on_bar(stub, _bar(100.0))
        self.assertEqual(calls, [("enter", "LONG", 100.0)])


class ConfigContractTest(unittest.TestCase):
    def test_preset_loads_into_config_class(self) -> None:
        preset = json.loads((PACKAGE / "configs" / "default.json").read_text())
        values = dict(preset["strategy"])
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        config = DmiThresholdReversalConfig(**values)
        DmiThresholdReversal(config)
        self.assertLessEqual(config.order_fraction, config.max_total_exposure_fraction)
        venue = preset["backtest"]["venues"]["BINANCE"]
        self.assertEqual(config.initial_capital, venue["starting_balance"])
        self.assertEqual(config.leverage, venue["default_leverage"])
        manifest = json.loads((PACKAGE / "marketplace.json").read_text())
        profile = manifest["execution_profile"]
        self.assertEqual(config.leverage, profile["default_leverage"])
        self.assertEqual(config.leverage, profile["required_leverage"])
        self.assertGreaterEqual(profile["maximum_supported_leverage"], config.leverage)
        definitions = {item["name"]: item for item in manifest["parameter_definitions"]}
        self.assertEqual(definitions.keys(), preset["strategy"].keys())
        self.assertEqual(definitions["max_equivalent_leverage"]["role"], "public_runtime")
        self.assertIs(definitions["max_equivalent_leverage"]["editable"], True)
        self.assertEqual(definitions["max_total_exposure_fraction"]["role"], "strategy_private")
        self.assertIs(definitions["max_total_exposure_fraction"]["editable"], False)

    def test_order_fraction_above_envelope_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "exposure envelope"):
            DmiThresholdReversal(_config(order_fraction=0.01, max_total_exposure_fraction=0.002))

    def test_stop_loss_below_lower_bound_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "stop_loss_pct"):
            DmiThresholdReversal(_config(stop_loss_pct=0.05))


if __name__ == "__main__":
    unittest.main()
