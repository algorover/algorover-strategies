import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.hurst_fld_cycle_state_bracket import (
    HurstFldCycleStateBracket,
    HurstFldCycleStateBracketConfig,
)
from strategies.hurst_fld_cycle_state_bracket.strategy import _FldEngine


class HurstFldCycleStateBracketTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = HurstFldCycleStateBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = HurstFldCycleStateBracket(config)
        self.assertEqual(strategy.config.trade_cycle, 3)

    def test_engine_numeric_path(self) -> None:
        engine = _FldEngine(signal_cycle=1, trade_cycle=3, trend_cycle=13, fld_smoothing=1)
        price = 100.0
        result = None
        for index in range(30):
            price += 0.5 if index % 3 else -0.2
            result = engine.update(price)
        self.assertIsNotNone(result)
        assert result is not None
        self.assertGreaterEqual(result.state, 0)


if __name__ == "__main__":
    unittest.main()
