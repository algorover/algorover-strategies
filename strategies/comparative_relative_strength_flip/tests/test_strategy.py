import unittest
from unittest.mock import Mock

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.comparative_relative_strength_flip import (
    ComparativeRelativeStrengthFlip,
    ComparativeRelativeStrengthFlipConfig,
)
from strategies.comparative_relative_strength_flip.strategy import crs_state


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = ComparativeRelativeStrengthFlipConfig(
            trade_instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            trade_bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            index_instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            index_bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = ComparativeRelativeStrengthFlip(config)
        self.assertEqual(strategy.config.crs_length, 10)

    def test_crs_state(self):
        self.assertEqual(crs_state(0.999, buy_band=0.9988, sell_band=0.996, close_band=0.9975, previous=0), 1)
        self.assertEqual(crs_state(0.995, buy_band=0.9988, sell_band=0.996, close_band=0.9975, previous=0), -1)
        self.assertEqual(crs_state(0.997, buy_band=0.9988, sell_band=0.996, close_band=0.9975, previous=1), 0)

    def test_advance_smoke(self):
        config = ComparativeRelativeStrengthFlipConfig(
            trade_instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            trade_bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            index_instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            index_bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            crs_length=3,
        )
        strategy = ComparativeRelativeStrengthFlip(config)
        strategy._latest_index_close = 40000.0
        bar_type = config.trade_bar_type
        px = 40000.0
        for i in range(15):
            px += i * 10.0
            bar = Bar(
                bar_type,
                Price.from_str(f"{px:.1f}"),
                Price.from_str(f"{px + 50:.1f}"),
                Price.from_str(f"{px - 50:.1f}"),
                Price.from_str(f"{px:.1f}"),
                Quantity.from_str("10.0"),
                i + 1,
                i + 1,
            )
            strategy._advance(bar, trade=False)

    def test_same_market_bar_updates_index_and_trade_paths(self):
        config = ComparativeRelativeStrengthFlipConfig(
            trade_instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            trade_bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            index_instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            index_bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = ComparativeRelativeStrengthFlip(config)
        bar = Bar(
            config.trade_bar_type,
            Price.from_str("40000"),
            Price.from_str("40100"),
            Price.from_str("39900"),
            Price.from_str("40050"),
            Quantity.from_str("10"),
            1,
            1,
        )
        strategy._advance = Mock()
        strategy.on_historical_data(bar)
        self.assertEqual(strategy._latest_index_close, 40050.0)
        strategy._advance.assert_called_once_with(bar, trade=False)

        strategy._advance.reset_mock()
        strategy.trade_instrument = Mock()
        strategy.on_bar(bar)
        strategy._advance.assert_called_once_with(bar, trade=True)


if __name__ == "__main__":
    unittest.main()
