import ast
import json
from pathlib import Path
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision

import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bb_cci_ma_cross_atr_bracket_flip import (
    BbCciMaCrossAtrBracketFlip,
    BbCciMaCrossAtrBracketFlipConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = BbCciMaCrossAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"), initial_capital=100000.0, leverage=1.0, order_fraction=0.3, max_total_exposure_fraction=1.0, max_equivalent_leverage=1.0,
        )
        strategy = BbCciMaCrossAtrBracketFlip(config)
        self.assertEqual(strategy.config.ma_length, 50)

    def test_advance_numeric_path(self) -> None:
        config = BbCciMaCrossAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"), initial_capital=100000.0, leverage=1.0, order_fraction=0.3, max_total_exposure_fraction=1.0, max_equivalent_leverage=1.0,
            ma_length=5,
            cci_turbo_length=3,
            cci_length=3,
            atr_length=3,
        )
        strategy = BbCciMaCrossAtrBracketFlip(config)
        bar_type = config.bar_type
        close = 50000.0
        for index in range(20):
            close += 100.0
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 50:.2f}"),
                high=Price.from_str(f"{close + 150:.2f}"),
                low=Price.from_str(f"{close - 150:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("100"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            state = strategy._advance(bar, trade=index >= 10)
            if index >= 10 and state is not None:
                self.assertIn("long", state)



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
