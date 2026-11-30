import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.golden_trade_hour_strategy import GoldenTradeHourStrategy
from strategies.golden_trade_hour_strategy import GoldenTradeHourStrategyConfig
from strategies.golden_trade_hour_strategy.strategy import TradeHourSignal


class GoldenTradeHourStrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = GoldenTradeHourStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            roc_period=1,
            source="close",
            timezone="Europe/London",
            order_quantity=1.0,
        )
        strategy = GoldenTradeHourStrategy(config)
        self.assertEqual(config.roc_period, 1)
        self.assertEqual(config.source, "close")
        self.assertIsInstance(strategy, GoldenTradeHourStrategy)

    def test_signal_preserves_buy_and_inverse_roc_directions(self) -> None:
        signal = TradeHourSignal(roc_period=1)
        self.assertEqual(signal.update(100.0, 8), (False, False))
        self.assertEqual(signal.update(110.0, 10), (True, True))
        self.assertEqual(signal.update(99.0, 12), (False, False))

    def test_zero_roc_does_not_create_an_inverse_signal(self) -> None:
        signal = TradeHourSignal(roc_period=1)
        signal.update(100.0, 8)
        self.assertEqual(signal.update(100.0, 10), (False, False))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = GoldenTradeHourStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            roc_period=strategy_values["roc_period"],
            source=strategy_values["source"],
            timezone=strategy_values["timezone"],
            order_quantity=strategy_values["order_quantity"],
            warmup_days=strategy_values["warmup_days"],
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])


if __name__ == "__main__":
    unittest.main()
