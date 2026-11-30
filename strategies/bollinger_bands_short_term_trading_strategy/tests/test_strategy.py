import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.bollinger_bands_short_term_trading_strategy import (
    BollingerBandsShortTermTradingStrategy,
)
from strategies.bollinger_bands_short_term_trading_strategy import (
    BollingerBandsShortTermTradingStrategyConfig,
)


PACKAGE_DIR = Path(__file__).resolve().parents[1]


class StrategyTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = BollingerBandsShortTermTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            length=20,
            mult=2.0,
            initial_capital=100000.0, leverage=1.0, order_fraction=0.3,
            max_total_exposure_fraction=0.3, max_equivalent_leverage=5.0,
        )
        strategy = BollingerBandsShortTermTradingStrategy(config)
        self.assertEqual(strategy.config.length, 20)
        self.assertEqual(strategy.config.mult, 2.0)

    def test_signal_direction_matches_source_crosses(self):
        signal = BollingerBandsShortTermTradingStrategy._cross_signal
        self.assertEqual(
            signal(
                prev_close=98.0,
                prev_upper=102.0,
                prev_lower=98.0,
                close=99.0,
                upper=103.0,
                lower=98.5,
            ),
            1,
        )
        self.assertEqual(
            signal(
                prev_close=102.0,
                prev_upper=102.0,
                prev_lower=98.0,
                close=101.0,
                upper=101.5,
                lower=97.5,
            ),
            -1,
        )
        self.assertEqual(
            signal(
                prev_close=100.0,
                prev_upper=102.0,
                prev_lower=98.0,
                close=100.5,
                upper=102.5,
                lower=98.5,
            ),
            0,
        )
        self.assertEqual(
            signal(
                prev_close=100.0,
                prev_upper=100.0,
                prev_lower=100.0,
                close=100.0,
                upper=101.0,
                lower=99.0,
            ),
            -1,
        )

    def test_population_standard_deviation_and_warmup(self):
        config = BollingerBandsShortTermTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            length=2,
            mult=2.0,
            initial_capital=100000.0, leverage=1.0, order_fraction=0.3,
            max_total_exposure_fraction=0.3, max_equivalent_leverage=5.0,
        )
        strategy = BollingerBandsShortTermTradingStrategy(config)
        self.assertIsNone(strategy._advance(1.0))
        self.assertEqual(strategy._advance(3.0), 0)
        self.assertEqual(strategy._bands(), (2.0, 4.0, 0.0))

    def test_default_preset_is_loadable_and_consistent(self):
        payload = json.loads((PACKAGE_DIR / "configs" / "default.json").read_text())
        strategy_payload = payload["strategy"]
        config = BollingerBandsShortTermTradingStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_payload["instrument_id"]),
            bar_type=BarType.from_str(strategy_payload["bar_type"]),
            length=strategy_payload["length"],
            mult=strategy_payload["mult"],
            initial_capital=strategy_payload["initial_capital"],
            leverage=strategy_payload["leverage"],
            order_fraction=strategy_payload["order_fraction"],
            max_total_exposure_fraction=strategy_payload["max_total_exposure_fraction"],
            max_equivalent_leverage=strategy_payload["max_equivalent_leverage"],
            warmup_days=strategy_payload["warmup_days"],
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, config.length)

    def test_managed_sizing_and_safe_exit_topology(self):
        import inspect

        source = inspect.getsource(BollingerBandsShortTermTradingStrategy)
        self.assertIn("sizing_snapshot(self, price)", source)
        self.assertIn("current_gross_exposure", source)
        self.assertIn("reserved_open_order_exposure", source)
        self.assertIn("max_equivalent_leverage", source)
        self.assertIn("_pending_direction", source)
        self.assertIn("reduce_only=True", source)
        self.assertIn("stop_loss_pct", source)
        self.assertIn("max_hold_bars", source)

    def test_local_discovery(self):
        descriptor = resolve_strategy(
            "bollinger_bands_short_term_trading_strategy",
        strategies_root=Path(__file__).parents[2])
        self.assertIs(descriptor.strategy_cls, BollingerBandsShortTermTradingStrategy)
        self.assertIs(descriptor.config_cls, BollingerBandsShortTermTradingStrategyConfig)


if __name__ == "__main__":
    unittest.main()
