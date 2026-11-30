import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_hurst_fld_745dd import (
    TvHurstFld745dd,
    TvHurstFld745ddConfig,
)
from strategies.tv_hurst_fld_745dd.strategy import _FldEngine


class TvHurstFld745ddTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = TvHurstFld745ddConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = TvHurstFld745dd(config)
        self.assertEqual(strategy.config.trade_cycle, 20)

    def test_engine_numeric_path(self) -> None:
        engine = _FldEngine(signal_cycle=5, trade_cycle=20, trend_cycle=80, fld_smoothing=1)
        price = 100.0
        result = None
        for index in range(120):
            price += 0.5 if index % 3 else -0.2
            result = engine.update(price)
        self.assertIsNotNone(result)
        assert result is not None
        self.assertGreaterEqual(result.state, 0)


if __name__ == "__main__":
    unittest.main()
