import ast
import json
from pathlib import Path
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision

import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bb_lower_fast_rsi_exit_long import BbLowerFastRsiExitLong, BbLowerFastRsiExitLongConfig


def _bar(bar_type: BarType, open_: float, close: float, low: float, ts: int) -> Bar:
    high = max(open_, close) + 100.0
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = BbLowerFastRsiExitLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            bb_length=10,
            fast_rsi_length=5,
            body_avg_length=5,
                    initial_capital=100000.0, leverage=1.0, order_fraction=0.3, max_total_exposure_fraction=1.0, max_equivalent_leverage=1.0,)
        self.strategy = BbLowerFastRsiExitLong(self.config)

    def test_config_constructs(self) -> None:
        self.assertTrue(self.config.use_rsi_filter)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(25):
            close += -800.0 if index % 2 == 0 else 400.0
            low = close - 1200.0
            open_ = close + 200.0
            result = self.strategy._advance(
                _bar(self.bar_type, open_, close, low, index),
                trade=False,
            )
            self.assertIsNone(result)
        result = self.strategy._advance(
            _bar(self.bar_type, close + 200.0, close, close - 1200.0, 25),
            trade=True,
        )
        self.assertIsNotNone(result)
        self.assertIn("entry", result)

    def test_same_bar_entry_then_exit_flags(self) -> None:
        config = BbLowerFastRsiExitLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            bb_length=10,
            fast_rsi_length=5,
            body_avg_length=5,
            use_rsi_filter=False,
                    initial_capital=100000.0, leverage=1.0, order_fraction=0.3, max_total_exposure_fraction=1.0, max_equivalent_leverage=1.0,)
        strategy = BbLowerFastRsiExitLong(config)
        close = 50000.0
        for index in range(25):
            close += -800.0 if index % 2 == 0 else 400.0
            strategy._advance(
                _bar(self.bar_type, close + 200.0, close, close - 1200.0, index),
                trade=False,
            )
        hammer_close = close + 800.0
        result = strategy._advance(
            _bar(self.bar_type, close, hammer_close, close - 2000.0, 30),
            trade=True,
        )
        self.assertIsNotNone(result)
        self.assertTrue(result["entry"])
        self.assertTrue(result["exit"])



    def test_existing_position_or_reserved_order_rejects_second_opening(self) -> None:
        preset = json.loads(
            (Path(__file__).resolve().parents[1] / "configs" / "default.json").read_text(encoding="utf-8")
        )
        params = preset["strategy"]
        decision_kwargs = {
            "initial_capital": float(params["initial_capital"]),
            "leverage": float(params["leverage"]),
            "order_fraction": float(params["order_fraction"]),
            "max_total_exposure_fraction": float(params["max_total_exposure_fraction"]),
            "max_equivalent_leverage": float(params["max_equivalent_leverage"]),
            "price": 100.0,
            "contract_multiplier": 1.0,
            "current_equity": float(params["initial_capital"]),
        }
        flat = capital_fraction_decision(
            current_gross_exposure=0.0,
            reserved_open_order_exposure=0.0,
            **decision_kwargs,
        )
        blocked = flat.maximum_notional - flat.target_notional + 1.0
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                current_gross_exposure=blocked,
                reserved_open_order_exposure=0.0,
                **decision_kwargs,
            )
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                current_gross_exposure=0.0,
                reserved_open_order_exposure=blocked,
                **decision_kwargs,
            )

    def test_capital_fraction_decision_requires_explicit_exposure_args(self) -> None:
        source = Path(__file__).resolve().parents[1] / "strategy.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and ast.unparse(node.func).endswith("capital_fraction_decision")
        ]
        self.assertTrue(calls)
        required = {"current_equity", "current_gross_exposure", "reserved_open_order_exposure"}
        for call in calls:
            self.assertTrue(required.issubset({keyword.arg for keyword in call.keywords}))

if __name__ == "__main__":
    unittest.main()
