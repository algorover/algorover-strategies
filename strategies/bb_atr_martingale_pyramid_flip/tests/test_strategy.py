import ast
import json
from pathlib import Path
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision

import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bb_atr_martingale_pyramid_flip import (
    BbAtrMartingalePyramidFlip,
    BbAtrMartingalePyramidFlipConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL")


def _bar(close: float, index: int) -> Bar:
    ts = index * 5 * 60_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 40:.2f}"),
        low=Price.from_str(f"{close - 40:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = BbAtrMartingalePyramidFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE, initial_capital=100000.0, leverage=1.0, order_fraction=0.3, max_total_exposure_fraction=1.0, max_equivalent_leverage=1.0,
        )
        strategy = BbAtrMartingalePyramidFlip(config)
        self.assertEqual(strategy.config.bb_length, 26)
        self.assertEqual(strategy.config.max_adds, 4)
        self.assertFalse(strategy.config.use_mid_entry)

    def test_advance_synthetic_bars(self):
        config = BbAtrMartingalePyramidFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE, initial_capital=100000.0, leverage=1.0, order_fraction=0.3, max_total_exposure_fraction=1.0, max_equivalent_leverage=1.0,
        )
        strategy = BbAtrMartingalePyramidFlip(config)
        price = 60000.0
        result = None
        for i in range(40):
            price += 120.0 if i % 3 == 0 else -80.0
            result = strategy._advance(_bar(price, i + 1), trade=False)
        result = strategy._advance(_bar(price, 41), trade=True)
        self.assertIsNotNone(result)
        self.assertEqual(len(result), 4)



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

    def test_last_allowed_add_succeeds_and_next_is_rejected(self) -> None:
        preset = json.loads(
            (Path(__file__).resolve().parents[1] / "configs" / "default.json").read_text(encoding="utf-8")
        )
        params = preset["strategy"]
        max_adds = int(params["max_adds"])
        add_multiplier = float(params["add_multiplier"])
        multipliers = [1.0] + [add_multiplier] * max_adds
        base_kwargs = {
            "initial_capital": float(params["initial_capital"]),
            "leverage": float(params["leverage"]),
            "order_fraction": float(params["order_fraction"]),
            "max_total_exposure_fraction": float(params["max_total_exposure_fraction"]),
            "max_equivalent_leverage": float(params["leverage"]) * float(params["max_total_exposure_fraction"]),  # Explicit ladder test cap.
            "price": 100.0,
            "contract_multiplier": 1.0,
            "current_equity": float(params["initial_capital"]),
        }
        gross = 0.0
        last = None
        for multiplier in multipliers:
            last = capital_fraction_decision(
                current_gross_exposure=gross,
                reserved_open_order_exposure=0.0,
                strategy_size_multiplier=multiplier,
                **base_kwargs,
            )
            gross += last.target_notional
        self.assertIsNotNone(last)
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                current_gross_exposure=gross,
                reserved_open_order_exposure=0.0,
                strategy_size_multiplier=add_multiplier,
                **base_kwargs,
            )

if __name__ == "__main__":
    unittest.main()
