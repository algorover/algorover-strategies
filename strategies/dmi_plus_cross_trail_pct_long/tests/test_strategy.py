import ast
import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.dmi_plus_cross_trail_pct_long import (
    DmiPlusCrossTrailPctLong,
    DmiPlusCrossTrailPctLongConfig,
)
from strategies.dmi_plus_cross_trail_pct_long import strategy as module

PACKAGE = Path(__file__).resolve().parents[1]
PRESET = json.loads((PACKAGE / "configs" / "default.json").read_text())["strategy"]


def _sizing_strategy(**overrides):
    cfg = dict(PRESET, **overrides)
    return SimpleNamespace(
        config=SimpleNamespace(**cfg),
        portfolio=object(),
        cache=object(),
        instrument=SimpleNamespace(
            multiplier=2.0,
            min_quantity=0.01,
            min_notional=1.0,
            make_qty=lambda raw, round_down: int(raw * 100) / 100,
        ),
    )


def _size(strategy, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity if equity is not None else strategy.config.initial_capital,
        current_gross_exposure=gross,
        reserved_open_order_exposure=reserved,
    )
    out = io.StringIO()
    with patch.object(module, "account_exposure_snapshot", return_value=snapshot) as reader:
        with redirect_stdout(out):
            result = DmiPlusCrossTrailPctLong._qty(strategy, 100.0)
    reader.assert_called_once_with(
        strategy.portfolio, strategy.cache, [strategy.config.instrument_id], fallback_price=100.0,
    )
    line = out.getvalue().strip()
    assert line.startswith("EDGE_EVENT ")
    return result, json.loads(line.removeprefix("EDGE_EVENT "))


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 2:.2f}"),
        low=Price.from_str(f"{close - 2:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(1000),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = DmiPlusCrossTrailPctLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = DmiPlusCrossTrailPctLong(config)
        self.assertEqual(strategy.config.trail_loss_pct, 3.0)

    def test_preset_loads_into_config(self) -> None:
        values = dict(PRESET)
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        config = DmiPlusCrossTrailPctLongConfig(**values)
        strategy = DmiPlusCrossTrailPctLong(config)
        self.assertEqual(strategy.config.order_fraction, 0.3)
        self.assertEqual(strategy.config.leverage, 1.0)
        self.assertEqual(strategy.config.max_equivalent_leverage, 10.0)
        self.assertLessEqual(config.order_fraction, config.max_total_exposure_fraction)

    def test_invalid_config_rejected(self) -> None:
        base = dict(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        with self.assertRaises(ValueError):
            DmiPlusCrossTrailPctLong(DmiPlusCrossTrailPctLongConfig(
                **base, order_fraction=0.5, max_total_exposure_fraction=0.36,
            ))
        with self.assertRaises(ValueError):
            DmiPlusCrossTrailPctLong(DmiPlusCrossTrailPctLongConfig(**base, trail_loss_pct=100.0))

    def test_manifest_parameters_match_preset(self) -> None:
        manifest = json.loads((PACKAGE / "marketplace.json").read_text())
        definitions = {item["name"]: item for item in manifest["parameter_definitions"]}
        self.assertEqual(definitions.keys(), PRESET.keys())
        for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
            self.assertEqual(definitions[name]["role"], "public_runtime")
        self.assertEqual(definitions["max_total_exposure_fraction"]["role"], "strategy_private")
        self.assertIs(definitions["max_total_exposure_fraction"]["editable"], False)
        profile = manifest["execution_profile"]
        venue = json.loads((PACKAGE / "configs" / "default.json").read_text())["backtest"]["venues"]["BINANCE"]
        self.assertEqual(profile["default_leverage"], PRESET["leverage"])
        self.assertEqual(profile["required_leverage"], PRESET["leverage"])
        self.assertEqual(venue["default_leverage"], PRESET["leverage"])
        self.assertEqual(venue["starting_balance"], PRESET["initial_capital"])
        self.assertGreaterEqual(profile["maximum_supported_leverage"], PRESET["leverage"])

    def test_advance_synthetic_bars(self) -> None:
        config = DmiPlusCrossTrailPctLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = DmiPlusCrossTrailPctLong(config)
        for i in range(30):
            strategy._advance(_bar(100.0 + i, i + 1), trade=False)


class ManagedSizingTests(unittest.TestCase):
    def test_approval_linear_in_leverage_with_contract_multiplier(self) -> None:
        quantities = []
        for leverage in (1.0, 2.0):
            strategy = _sizing_strategy(leverage=leverage, max_equivalent_leverage=5.0)
            quantity, event = _size(strategy)
            self.assertEqual(event["event"], "order_sizing.approved")
            self.assertEqual(event["strategy_slug"], "dmi-plus-cross-trail-pct-long")
            cfg = strategy.config
            expected = cfg.initial_capital * leverage * cfg.order_fraction / (100.0 * 2.0)
            self.assertAlmostEqual(float(quantity), expected)
            self.assertEqual(event["context"]["current_gross_exposure"], 0.0)
            quantities.append(float(quantity))
        self.assertAlmostEqual(quantities[1], 2 * quantities[0])

    def _assert_exposure_rejection(self, **snapshot) -> None:
        quantity, event = _size(_sizing_strategy(), **snapshot)
        self.assertIsNone(quantity)
        self.assertEqual(event["event"], "order_sizing.rejected")
        self.assertEqual(event["error"]["code"], "order_sizing_exposure_limit_exceeded")
        self.assertEqual(event["error"]["effect"], "known_no_effect")
        self.assertIs(event["error"]["retry_safe"], False)
        self.assertEqual(event["error"]["recovery"], "correct_input")

    def test_rejects_with_existing_position(self) -> None:
        cfg = _sizing_strategy().config
        self._assert_exposure_rejection(gross=cfg.initial_capital * cfg.max_equivalent_leverage)

    def test_rejects_with_reserved_opening_order(self) -> None:
        cfg = _sizing_strategy().config
        self._assert_exposure_rejection(reserved=cfg.initial_capital * cfg.max_equivalent_leverage)

    def test_drawdown_still_approves_opening(self) -> None:
        cfg = _sizing_strategy().config
        quantity, event = _size(
            _sizing_strategy(),
            equity=cfg.initial_capital * cfg.order_fraction / (2 * cfg.max_total_exposure_fraction),
        )
        self.assertIsNotNone(quantity)
        self.assertEqual(event["event"], "order_sizing.approved")

    def test_every_sizing_call_passes_explicit_exposure(self) -> None:
        tree = ast.parse((PACKAGE / "strategy.py").read_text())
        calls = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "capital_fraction_decision"
        ]
        self.assertTrue(calls)
        required = {
            "current_equity", "current_gross_exposure",
            "reserved_open_order_exposure", "max_equivalent_leverage",
        }
        for call in calls:
            self.assertLessEqual(required, {kw.arg for kw in call.keywords})

    def test_no_account_balance_reads(self) -> None:
        source = (PACKAGE / "strategy.py").read_text()
        self.assertNotIn("balance_total", source)
        self.assertNotIn("account_for_venue", source)


class RiskExitTests(unittest.TestCase):
    def _harness(self, state):
        calls = []
        strategy = SimpleNamespace(
            config=SimpleNamespace(instrument_id="TEST", trail_loss_pct=3.0),
            signal_bar_type="BAR",
            instrument=object(),
            portfolio=SimpleNamespace(is_net_long=lambda ident: state["long"]),
            _prev_high=110.0,
            _trail_stop=0.0,
            _exit_pending=False,
            _advance=Mock(return_value=(False, False)),
            _has_pending=lambda: state["pending"],
            cancel_all_orders=lambda ident: calls.append(("cancel", ident)),
            close_all_positions=lambda ident, reduce_only: calls.append(("close", ident, reduce_only)),
            _enter=Mock(return_value=True),
        )
        strategy._continue_exit = MethodType(DmiPlusCrossTrailPctLong._continue_exit, strategy)
        return strategy, calls

    @staticmethod
    def _bar(low: float):
        return SimpleNamespace(
            bar_type="BAR",
            low=SimpleNamespace(as_double=lambda: low),
            close=SimpleNamespace(as_double=lambda: low + 1.0),
        )

    def test_trail_exit_reduce_only_and_latches_until_flat(self) -> None:
        state = {"long": True, "pending": False}
        strategy, calls = self._harness(state)
        # Long without a known stop: trail initializes at 110 * 0.97 = 106.7 and triggers.
        DmiPlusCrossTrailPctLong.on_bar(strategy, self._bar(100.0))
        self.assertTrue(strategy._exit_pending)
        self.assertEqual(calls, [("cancel", "TEST"), ("close", "TEST", True)])
        strategy._enter.assert_not_called()

        calls.clear()
        state["long"] = False
        state["pending"] = True
        DmiPlusCrossTrailPctLong.on_bar(strategy, self._bar(120.0))
        self.assertEqual(calls, [("cancel", "TEST")])
        self.assertTrue(strategy._exit_pending)

        calls.clear()
        state["long"] = True
        state["pending"] = False
        # Price recovered above the stop, exit stays latched while still long.
        DmiPlusCrossTrailPctLong.on_bar(strategy, self._bar(120.0))
        self.assertEqual(calls, [("cancel", "TEST"), ("close", "TEST", True)])

        calls.clear()
        state["long"] = False
        strategy._advance = Mock(return_value=(True, False))
        DmiPlusCrossTrailPctLong.on_bar(strategy, self._bar(120.0))
        self.assertFalse(strategy._exit_pending)
        self.assertAlmostEqual(strategy._trail_stop, 110.0 * 0.97)
        strategy._enter.assert_called_once()

    def test_no_exit_while_above_trail(self) -> None:
        state = {"long": True, "pending": False}
        strategy, calls = self._harness(state)
        strategy._trail_stop = 100.0
        DmiPlusCrossTrailPctLong.on_bar(strategy, self._bar(107.0))
        self.assertFalse(strategy._exit_pending)
        self.assertAlmostEqual(strategy._trail_stop, 110.0 * 0.97)
        self.assertEqual(calls, [])

    def test_on_stop_cancels_and_closes_reduce_only(self) -> None:
        calls = []
        strategy = SimpleNamespace(
            config=SimpleNamespace(instrument_id="TEST"), signal_bar_type="BAR",
            cancel_all_orders=lambda ident: calls.append("cancel"),
            close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
            unsubscribe_bars=lambda bar_type: calls.append("unsubscribe"),
        )
        DmiPlusCrossTrailPctLong.on_stop(strategy)
        self.assertEqual(calls, ["cancel", ("close", True), "unsubscribe"])


if __name__ == "__main__":
    unittest.main()
