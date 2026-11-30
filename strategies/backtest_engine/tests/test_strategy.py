import ast
import io
import json
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from strategies.backtest_engine import BacktestEngine, BacktestEngineConfig


BAR_TYPE = BarType.from_str("ETHUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")


def _decision(*, current_gross_exposure: float, reserved_open_order_exposure: float):
    return capital_fraction_decision(
        initial_capital=10_000.0,
        leverage=1.0,
        order_fraction=1.0,
        max_total_exposure_fraction=1.0,
        max_equivalent_leverage=1.0,
        price=3_000.0,
        current_equity=10_000.0,
        current_gross_exposure=current_gross_exposure,
        reserved_open_order_exposure=reserved_open_order_exposure,
    )


class BacktestEngineContractTests(unittest.TestCase):
    def test_config_constructs_with_managed_capital_fields(self) -> None:
        strategy = BacktestEngine(
            BacktestEngineConfig(
                instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                initial_capital=10_000.0,
                order_fraction=1.0,
            )
        )
        self.assertEqual(strategy.config.fast_period, 50)

    def test_existing_position_or_reserved_order_rejects_second_opening(self) -> None:
        with self.assertRaises(OrderSizingError):
            _decision(current_gross_exposure=1.0, reserved_open_order_exposure=10_000.0)
        with self.assertRaises(OrderSizingError):
            _decision(current_gross_exposure=10_000.0, reserved_open_order_exposure=0.0)

    def test_capital_fraction_decision_has_explicit_exposure_inputs(self) -> None:
        source = Path(__file__).resolve().parents[1] / "strategy.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and ast.unparse(node.func).endswith("capital_fraction_decision")
        ]
        self.assertTrue(calls)
        required = {"current_equity", "current_gross_exposure", "reserved_open_order_exposure"}
        for call in calls:
            self.assertTrue(required.issubset({keyword.arg for keyword in call.keywords}))

    def test_managed_sizing_scales_with_leverage(self) -> None:
        strategy = BacktestEngine(
            BacktestEngineConfig(
                instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                initial_capital=1_000.0,
                leverage=2.0,
                order_fraction=0.25,
            )
        )
        strategy.instrument = SimpleNamespace(
            multiplier=1.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: SimpleNamespace(as_double=lambda: raw),
        )
        output = io.StringIO()
        with redirect_stdout(output):
            quantity = strategy._position_quantity(100.0)

        self.assertEqual(quantity.as_double(), 5.0)
        payload = json.loads(output.getvalue().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["event"], "order_sizing.approved")
        self.assertEqual(payload["context"]["target_notional"], 500.0)
        self.assertEqual(payload["context"]["leverage"], 2.0)


if __name__ == "__main__":
    unittest.main()
