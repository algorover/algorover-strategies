import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.wavetrend_oscillator_divergence_strategy import (
    WaveTrendOscillatorDivergence,
)
from strategies.wavetrend_oscillator_divergence_strategy import (
    WaveTrendOscillatorDivergenceConfig,
)
from strategies.wavetrend_oscillator_divergence_strategy.strategy import PineRma
from strategies.wavetrend_oscillator_divergence_strategy.strategy import divergence_signals
from strategies.wavetrend_oscillator_divergence_strategy.strategy import (
    risk_position_quantity,
)


class WaveTrendOscillatorDivergenceTest(unittest.TestCase):
    def test_package_exports_exactly_one_strategy_pair(self) -> None:
        self.assertTrue(issubclass(WaveTrendOscillatorDivergenceConfig, StrategyConfig))
        self.assertTrue(issubclass(WaveTrendOscillatorDivergence, Strategy))
        self.assertEqual(
            __import__(
                "strategies.wavetrend_oscillator_divergence_strategy",
                fromlist=["__all__"],
            ).__all__,
            [
                "WaveTrendOscillatorDivergence",
                "WaveTrendOscillatorDivergenceConfig",
            ],
        )

    def test_source_defaults_through_explicit_config(self) -> None:
        config = WaveTrendOscillatorDivergenceConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"
            ),
        )
        self.assertEqual(config.channel_length, 10)
        self.assertEqual(config.average_length, 21)
        self.assertEqual(config.overbought_level_1, 60.0)
        self.assertEqual(config.overbought_level_2, 53.0)
        self.assertEqual(config.oversold_level_1, -60.0)
        self.assertEqual(config.oversold_level_2, -53.0)
        self.assertEqual(config.risk_percentage, 1.0)
        self.assertEqual(config.stop_loss_atr_multiplier, 1.5)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = WaveTrendOscillatorDivergenceConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            channel_length=strategy["channel_length"],
            average_length=strategy["average_length"],
            overbought_level_1=strategy["overbought_level_1"],
            overbought_level_2=strategy["overbought_level_2"],
            oversold_level_1=strategy["oversold_level_1"],
            oversold_level_2=strategy["oversold_level_2"],
            risk_percentage=strategy["risk_percentage"],
            stop_loss_atr_multiplier=strategy["stop_loss_atr_multiplier"],
            atr_period=strategy["atr_period"],
            divergence_period=strategy["divergence_period"],
            warmup_days=strategy["warmup_days"],
        )
        self.assertEqual(str(config.instrument_id), strategy["instrument_id"])
        self.assertTrue(str(config.bar_type).startswith(f"{strategy['instrument_id']}-"))
        self.assertGreaterEqual(config.warmup_days, config.average_length)

    def test_divergence_direction_and_strict_comparisons(self) -> None:
        self.assertEqual(
            divergence_signals([1.0, 2.0, 3.0, 4.0, 4.5, 5.0], 9.0, 10.0),
            (True, False),
        )
        self.assertEqual(
            divergence_signals([6.0, 5.0, 4.0, 3.0, 2.0, 1.0], 11.0, 10.0),
            (False, True),
        )
        self.assertEqual(
            divergence_signals([1.0, 1.0, 2.0, 3.0, 4.0, 5.0], 9.0, 10.0),
            (False, False),
        )

    def test_risk_sizing_uses_equity_percentage_and_stop_distance(self) -> None:
        self.assertEqual(risk_position_quantity(10000.0, 1.0, 50.0), 2.0)
        with self.assertRaisesRegex(ValueError, "Stop distance must be positive"):
            risk_position_quantity(10000.0, 1.0, 0.0)

    def test_atr_uses_wilder_seed_and_update(self) -> None:
        rma = PineRma(3)
        self.assertIsNone(rma.update(3.0))
        self.assertIsNone(rma.update(6.0))
        self.assertEqual(rma.update(9.0), 6.0)
        self.assertEqual(rma.update(12.0), 8.0)

    def test_local_discovery(self) -> None:
        descriptor = resolve_strategy(
            "wavetrend_oscillator_divergence_strategy"
        , strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, WaveTrendOscillatorDivergence)
        self.assertIs(descriptor.config_cls, WaveTrendOscillatorDivergenceConfig)


if __name__ == "__main__":
    unittest.main()
