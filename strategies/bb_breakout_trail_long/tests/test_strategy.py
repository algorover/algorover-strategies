import ast
import json
from pathlib import Path
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision

import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bb_breakout_trail_long import BbBreakoutTrailLong, BbBreakoutTrailLongConfig


def _bar(close: float, high: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-6-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{close - 1:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = BbBreakoutTrailLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-6-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0, leverage=1.0, order_fraction=0.3,
            max_total_exposure_fraction=1.0, max_equivalent_leverage=1.0,
        )
        strategy = BbBreakoutTrailLong(config)
        self.assertEqual(strategy.config.boll_length, 20)

    def test_advance_synthetic_bars(self):
        config = BbBreakoutTrailLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-6-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0, leverage=1.0, order_fraction=0.3,
            max_total_exposure_fraction=1.0, max_equivalent_leverage=1.0,
        )
        strategy = BbBreakoutTrailLong(config)
        price = 100.0
        for i in range(30):
            price += 0.6 if i % 2 == 0 else -0.2
            result = strategy._advance(_bar(price, price + 1, i + 1), trade=False)
        self.assertIsNone(result)

    def test_trade_window_keeps_breakout_history_aligned_after_warmup(self):
        config = BbBreakoutTrailLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-6-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0, leverage=1.0, order_fraction=0.3,
            max_total_exposure_fraction=1.0, max_equivalent_leverage=1.0,
            boll_length=3, use_range=3, breakout_lookback=3,
        )
        strategy = BbBreakoutTrailLong(config)
        for i in range(12):
            # 交易路径必须覆盖 entry band 刚初始化、两条历史窗口长度不同的边界。
            result = strategy._advance(_bar(100.0 + i, 101.0 + i, i + 1), trade=True)
            self.assertTrue(result is None or "entry_stop" in result)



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
