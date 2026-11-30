import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.discovery import resolve_strategy
from strategies.kdj_rsi_crossover import KdjRsiCrossover, KdjRsiCrossoverConfig
from strategies.kdj_rsi_crossover.strategy import signal_direction


def _bar(high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


class KdjRsiCrossoverTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = KdjRsiCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            kdj_length=9,
            signal_length=3,
            rsi_fast_length=6,
            rsi_mid_length=12,
            rsi_slow_length=24,
            long_rsi_ceiling=40.0,
            short_rsi_floor=60.0,
        )
        strategy = KdjRsiCrossover(config)
        self.assertEqual(strategy.config.kdj_length, 9)
        self.assertEqual(strategy.config.rsi_slow_length, 24)

    def test_source_signal_boolean_precedence(self) -> None:
        self.assertEqual(
            signal_direction(
                kdj_cross_up=True,
                kdj_cross_down=False,
                rsi_cross_up=False,
                rsi_cross_down=False,
                rsi_fast=55.0,
                rsi_mid=50.0,
                long_rsi_ceiling=40.0,
                short_rsi_floor=60.0,
            ),
            "long",
        )
        self.assertEqual(
            signal_direction(
                kdj_cross_up=False,
                kdj_cross_down=True,
                rsi_cross_up=False,
                rsi_cross_down=False,
                rsi_fast=45.0,
                rsi_mid=50.0,
                long_rsi_ceiling=40.0,
                short_rsi_floor=60.0,
            ),
            "short",
        )

    def test_rsi_only_threshold_signals(self) -> None:
        common = {
            "kdj_cross_up": False,
            "kdj_cross_down": False,
            "rsi_mid": 50.0,
            "long_rsi_ceiling": 40.0,
            "short_rsi_floor": 60.0,
        }
        self.assertEqual(
            signal_direction(
                **common,
                rsi_cross_up=True,
                rsi_cross_down=False,
                rsi_fast=35.0,
            ),
            "long",
        )
        self.assertEqual(
            signal_direction(
                **common,
                rsi_cross_up=False,
                rsi_cross_down=True,
                rsi_fast=65.0,
            ),
            "short",
        )

    def test_kdj_uses_source_zero_seeded_bcwsma(self) -> None:
        config = KdjRsiCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            kdj_length=3,
            signal_length=3,
        )
        strategy = KdjRsiCrossover(config)
        strategy._advance(_bar(11.0, 9.0, 10.0, 1), trade=False)
        strategy._advance(_bar(12.0, 9.0, 11.0, 2), trade=False)
        strategy._advance(_bar(13.0, 9.0, 12.0, 3), trade=False)
        self.assertAlmostEqual(strategy._kdj_k, 25.0)
        self.assertAlmostEqual(strategy._kdj_d, 25.0 / 3.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = KdjRsiCrossoverConfig(
            instrument_id=InstrumentId.from_str(strategy_data.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_data.pop("bar_type")),
            **strategy_data,
        )
        self.assertGreater(config.warmup_days, config.rsi_slow_length)
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "kdj_rsi_crossover", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.config_cls, KdjRsiCrossoverConfig)
        self.assertIs(descriptor.strategy_cls, KdjRsiCrossover)


if __name__ == "__main__":
    unittest.main()
