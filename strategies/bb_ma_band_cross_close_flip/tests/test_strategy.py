import ast
import json
from pathlib import Path
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision

import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bb_ma_band_cross_close_flip import BbMaBandCrossCloseFlip, BbMaBandCrossCloseFlipConfig


def _bar(bar_type: BarType, close: float, index: int) -> Bar:
    ts = index * 14_400_000_000_000
    px = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=bar_type,
        open=px,
        high=Price.from_str(f"{close + 200:.2f}"),
        low=Price.from_str(f"{close - 200:.2f}"),
        close=px,
        volume=Quantity.from_str("10.0"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = BbMaBandCrossCloseFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
                    initial_capital=100000.0, leverage=1.0, order_fraction=0.3, max_total_exposure_fraction=1.0, max_equivalent_leverage=1.0,)
        strategy = BbMaBandCrossCloseFlip(config)
        self.assertEqual(strategy.config.bb_mult, 2.0)

    def test_advance_synthetic_bars(self) -> None:
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")
        config = BbMaBandCrossCloseFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=bar_type,
            ma_length=5,
            bb_length=5,
            warmup_days=90,
                    initial_capital=100000.0, leverage=1.0, order_fraction=0.3, max_total_exposure_fraction=1.0, max_equivalent_leverage=1.0,)
        strategy = BbMaBandCrossCloseFlip(config)
        bar_count = min(3000, config.warmup_days * 6)
        price = 50000.0
        for index in range(bar_count):
            price += 150.0 if index % 2 == 0 else -120.0
            enter_long, enter_short, exit_long, exit_short = strategy._advance(
                _bar(bar_type, price, index),
                trade=False,
            )
            self.assertIsInstance(enter_long, bool)
            self.assertIsInstance(enter_short, bool)
            self.assertIsInstance(exit_long, bool)
            self.assertIsInstance(exit_short, bool)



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
