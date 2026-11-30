from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.adx_efi_50_moving_average_channel_pullback import __all__
from strategies.adx_efi_50_moving_average_channel_pullback.strategy import AdxEfi50MovingAverageChannelPullbackStrategy
from strategies.adx_efi_50_moving_average_channel_pullback.strategy import AdxEfi50MovingAverageChannelPullbackStrategyConfig
from strategies.adx_efi_50_moving_average_channel_pullback.strategy import protection_prices
from strategies.adx_efi_50_moving_average_channel_pullback.strategy import source_signal


class SourceDefaultsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = AdxEfi50MovingAverageChannelPullbackStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )

    def test_explicit_config_preserves_fmz_numeric_defaults(self) -> None:
        self.assertEqual(self.config.channel_period, 50)
        self.assertEqual(self.config.trigger_period, 10)
        self.assertEqual(self.config.efi_short_period, 15)
        self.assertEqual(self.config.efi_long_period, 120)
        self.assertEqual(self.config.adx_period, 20)
        self.assertEqual(self.config.adx_smoothing_period, 20)
        self.assertEqual(self.config.adx_threshold, 20.0)
        self.assertEqual(self.config.atr_period, 14)
        self.assertEqual(self.config.stop_atr_multiple, 8.0)
        self.assertEqual(self.config.target_atr_multiple, 4.0)

    def test_source_long_and_short_signals_keep_their_direction(self) -> None:
        common = {
            "adx": 20.0,
            "open_price": 100.0,
            "channel_high": 101.0,
            "channel_low": 99.0,
            "trigger_average": 100.0,
            "adx_threshold": 20.0,
        }
        self.assertEqual(
            source_signal(
                short_efi=-1.0,
                previous_short_efi=-2.0,
                long_efi=3.0,
                **common,
            ),
            1,
        )
        self.assertEqual(
            source_signal(
                short_efi=1.0,
                previous_short_efi=2.0,
                long_efi=-3.0,
                **common,
            ),
            -1,
        )

    def test_source_signal_requires_the_adx_gate_and_pullback_trigger(self) -> None:
        self.assertEqual(
            source_signal(
                short_efi=-1.0,
                previous_short_efi=-2.0,
                long_efi=3.0,
                adx=19.99,
                open_price=100.0,
                channel_high=101.0,
                channel_low=99.0,
                trigger_average=100.0,
                adx_threshold=20.0,
            ),
            0,
        )

    def test_protection_uses_signal_bar_extremes_and_source_multiples(self) -> None:
        self.assertEqual(protection_prices(1, 105.0, 95.0, 2.0, 8.0, 4.0), (113.0, 79.0))
        self.assertEqual(protection_prices(-1, 105.0, 95.0, 2.0, 8.0, 4.0), (87.0, 121.0))


class PackageContractTest(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = AdxEfi50MovingAverageChannelPullbackStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            **{
                key: value
                for key, value in strategy.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, config.efi_long_period + 1)

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        exported = [
            AdxEfi50MovingAverageChannelPullbackStrategy,
            AdxEfi50MovingAverageChannelPullbackStrategyConfig,
        ]
        self.assertEqual(
            __all__,
            [
                "AdxEfi50MovingAverageChannelPullbackStrategy",
                "AdxEfi50MovingAverageChannelPullbackStrategyConfig",
            ],
        )
        self.assertEqual(sum(issubclass(item, StrategyConfig) for item in exported), 1)
        self.assertEqual(sum(issubclass(item, Strategy) for item in exported), 1)

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy("adx_efi_50_moving_average_channel_pullback", strategies_root=Path(__file__).parents[2])

        self.assertIs(resolved.strategy_cls, AdxEfi50MovingAverageChannelPullbackStrategy)
        self.assertIs(resolved.config_cls, AdxEfi50MovingAverageChannelPullbackStrategyConfig)


if __name__ == "__main__":
    unittest.main()
