import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ao_stochastic_divergence import (
    AoStochasticDivergence,
    AoStochasticDivergenceConfig,
)


class StrategyTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = AoStochasticDivergenceConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
            ao_fast_length=5,
            ao_slow_length=34,
            stoch_k_length=14,
            stoch_d_length=3,
            oversold_threshold=20.0,
            overbought_threshold=80.0,
        )
        strategy = AoStochasticDivergence(config)
        self.assertEqual(int(strategy.config.ao_slow_length), 34)

    def test_source_signal_directions_and_filters(self) -> None:
        signal = AoStochasticDivergence.signal_for_values
        self.assertEqual(
            signal(
                close=101.0,
                previous_close=100.0,
                ao=-2.0,
                previous_ao=-1.0,
                stoch_k=19.0,
                stoch_d=18.0,
                oversold_threshold=20.0,
                overbought_threshold=80.0,
            ),
            (True, False),
        )
        self.assertEqual(
            signal(
                close=99.0,
                previous_close=100.0,
                ao=2.0,
                previous_ao=1.0,
                stoch_k=81.0,
                stoch_d=82.0,
                oversold_threshold=20.0,
                overbought_threshold=80.0,
            ),
            (False, True),
        )
        self.assertEqual(
            signal(
                close=101.0,
                previous_close=100.0,
                ao=-2.0,
                previous_ao=-1.0,
                stoch_k=20.0,
                stoch_d=19.0,
                oversold_threshold=20.0,
                overbought_threshold=80.0,
            ),
            (False, False),
        )

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_payload = payload["strategy"]
        config = AoStochasticDivergenceConfig(**strategy_payload)
        AoStochasticDivergence(config)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])


if __name__ == "__main__":
    unittest.main()
