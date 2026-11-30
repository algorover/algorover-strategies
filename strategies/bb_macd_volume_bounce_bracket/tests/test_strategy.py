import ast
import json
from pathlib import Path
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision

import unittest
from datetime import datetime
from datetime import timezone

from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price
from nautilus_trader.model.objects import Quantity

from strategies.bb_macd_volume_bounce_bracket import (
    BbMacdVolumeBounceBracket,
    BbMacdVolumeBounceBracketConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar(close: float, index: int, volume: float = 100.0) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 3_600_000_000_000
    price = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=BAR_TYPE,
        open=price,
        high=price,
        low=price,
        close=price,
        volume=Quantity.from_str(f"{volume:.3f}"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = BbMacdVolumeBounceBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
                    initial_capital=100000.0, leverage=1.0, order_fraction=0.3, max_total_exposure_fraction=1.0, max_equivalent_leverage=1.0,)
        strategy = BbMacdVolumeBounceBracket(config)
        self.assertEqual(strategy.config.bb_period, 20)

    def test_advance_numeric_path(self):
        config = BbMacdVolumeBounceBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
                    initial_capital=100000.0, leverage=1.0, order_fraction=0.3, max_total_exposure_fraction=1.0, max_equivalent_leverage=1.0,)
        strategy = BbMacdVolumeBounceBracket(config)
        for index, close in enumerate([100.0 + i * 0.3 for i in range(35)], start=1):
            strategy._advance(_bar(close, index, volume=200.0 + index), trade=False)
        result = strategy._advance(_bar(110.0, 36, volume=500.0), trade=True)
        self.assertIsNotNone(result)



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
