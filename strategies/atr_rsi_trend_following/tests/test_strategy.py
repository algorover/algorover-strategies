from __future__ import annotations

from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
import json
from pathlib import Path
import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.atr_rsi_trend_following import AtrRsiTrendFollowingStrategy
from strategies.atr_rsi_trend_following import AtrRsiTrendFollowingStrategyConfig
from strategies.atr_rsi_trend_following.strategy import FLAT
from strategies.atr_rsi_trend_following.strategy import LONG
from strategies.atr_rsi_trend_following.strategy import SHORT
from strategies.atr_rsi_trend_following.strategy import SourceAtr
from strategies.atr_rsi_trend_following.strategy import source_entry_signal
from strategies.atr_rsi_trend_following.strategy import source_exit_prices


class SourceDefaultsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = AtrRsiTrendFollowingStrategyConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            atr_length=26,
            atr_ma_length=45,
            rsi_length=15,
            rsi_entry=10,
            atr_ma_norm_min=0.3,
            atr_ma_norm_max=0.7,
            trailing_percent=1.5,
            initial_capital=100000,
            order_fraction=0.3,
        )

    def test_explicit_config_preserves_fmz_arguments(self) -> None:
        self.assertEqual(self.config.atr_length, 26)
        self.assertEqual(self.config.atr_ma_length, 45)
        self.assertEqual(self.config.rsi_length, 15)
        self.assertEqual(self.config.rsi_entry, 10)
        self.assertEqual(self.config.atr_ma_norm_min, 0.3)
        self.assertEqual(self.config.atr_ma_norm_max, 0.7)
        self.assertEqual(self.config.trailing_percent, 1.5)


class SourceSignalTest(unittest.TestCase):
    def test_signal_preserves_strict_rsi_direction(self) -> None:
        common = {
            "atr_value": 6.0,
            "atr_average": 5.0,
            "close": 1000.0,
            "rsi_entry": 10,
            "atr_ma_norm_min": 0.3,
            "atr_ma_norm_max": 0.7,
        }
        self.assertEqual(source_entry_signal(rsi_value=60.0, **common), FLAT)
        self.assertEqual(source_entry_signal(rsi_value=60.01, **common), LONG)
        self.assertEqual(source_entry_signal(rsi_value=40.0, **common), FLAT)
        self.assertEqual(source_entry_signal(rsi_value=39.99, **common), SHORT)

    def test_signal_requires_both_atr_gates(self) -> None:
        common = {
            "close": 1000.0,
            "rsi_value": 80.0,
            "rsi_entry": 10,
            "atr_ma_norm_min": 0.3,
            "atr_ma_norm_max": 0.7,
        }
        self.assertEqual(
            source_entry_signal(atr_value=5.0, atr_average=5.0, **common),
            FLAT,
        )
        self.assertEqual(
            source_entry_signal(atr_value=8.0, atr_average=8.0, **common),
            FLAT,
        )
        self.assertEqual(
            source_entry_signal(atr_value=6.0, atr_average=5.0, **common),
            LONG,
        )

    def test_exit_prices_preserve_trailing_and_asymmetric_targets(self) -> None:
        self.assertEqual(
            source_exit_prices(
                side=LONG,
                entry_price=100.0,
                intra_trade_extreme=110.0,
                trailing_percent=1.5,
            ),
            (108.35, 103.0),
        )
        short_stop, short_limit = source_exit_prices(
            side=SHORT,
            entry_price=100.0,
            intra_trade_extreme=90.0,
            trailing_percent=1.5,
        )
        self.assertAlmostEqual(short_stop, 91.35)
        self.assertEqual(short_limit, 94.0)


class SourceAtrTest(unittest.TestCase):
    def test_wilder_seed_and_moving_average_warm_up(self) -> None:
        indicator = SourceAtr(atr_length=2, atr_ma_length=3)
        indicator.update(11.0, 9.0, 10.0)
        self.assertFalse(indicator.initialized)
        indicator.update(12.0, 10.0, 11.0)
        self.assertEqual(indicator.value, 2.0)
        indicator.update(13.0, 11.0, 12.0)
        indicator.update(14.0, 12.0, 13.0)
        self.assertTrue(indicator.initialized)
        self.assertEqual(indicator.average, 2.0)

    def test_reset_clears_state(self) -> None:
        indicator = SourceAtr(atr_length=1, atr_ma_length=1)
        indicator.update(11.0, 9.0, 10.0)
        self.assertTrue(indicator.initialized)
        indicator.reset()
        self.assertFalse(indicator.initialized)


class PackageContractTest(unittest.TestCase):
    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = AtrRsiTrendFollowingStrategyConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.atr_ma_norm_min, config.atr_ma_norm_max)
        self.assertGreaterEqual(config.warmup_days * 24, 89)
        self.assertEqual(payload["backtest"]["venues"]["BINANCE"]["starting_balance"], strategy["initial_capital"])
        for variant in payload["backtest"]["venue_variants"].values():
            for venue in variant["venues"].values():
                self.assertEqual(venue["starting_balance"], strategy["initial_capital"])

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        import strategies.atr_rsi_trend_following as package

        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(configs, [AtrRsiTrendFollowingStrategyConfig])
        self.assertEqual(strategies, [AtrRsiTrendFollowingStrategy])

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("atr_rsi_trend_following", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, AtrRsiTrendFollowingStrategy)
        self.assertIs(descriptor.config_cls, AtrRsiTrendFollowingStrategyConfig)



class ExposureSizingTest(unittest.TestCase):
    def test_existing_exposure_rejects_additional_opening_notional(self) -> None:
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=100000,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
                price=100.0,
                current_equity=100000,
                current_gross_exposure=70001.0,
                reserved_open_order_exposure=0.0,
            )

    def test_reserved_opening_exposure_rejects_second_entry(self) -> None:
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=100000,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
                price=100.0,
                current_equity=100000,
                current_gross_exposure=0.0,
                reserved_open_order_exposure=70001.0,
            )

if __name__ == "__main__":
    unittest.main()
