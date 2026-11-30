import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.adaptive_rsi_momentum import AdaptiveRsiMomentumStrategy
from strategies.adaptive_rsi_momentum import AdaptiveRsiMomentumStrategyConfig
from strategies.adaptive_rsi_momentum.strategy import exit_prices
from strategies.adaptive_rsi_momentum.strategy import exit_was_reached
from strategies.adaptive_rsi_momentum.strategy import source_signals


class AdaptiveRsiMomentumStrategyTest(unittest.TestCase):
    def test_package_exports_exactly_one_strategy_pair_and_discovers(self) -> None:
        package = __import__("strategies.adaptive_rsi_momentum", fromlist=["__all__"])
        self.assertEqual(
            package.__all__,
            ["AdaptiveRsiMomentumStrategy", "AdaptiveRsiMomentumStrategyConfig"],
        )
        self.assertTrue(issubclass(AdaptiveRsiMomentumStrategyConfig, StrategyConfig))
        self.assertTrue(issubclass(AdaptiveRsiMomentumStrategy, Strategy))
        descriptor = resolve_strategy("adaptive_rsi_momentum", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, AdaptiveRsiMomentumStrategy)
        self.assertIs(descriptor.config_cls, AdaptiveRsiMomentumStrategyConfig)

    def test_explicit_source_defaults_construct(self) -> None:
        config = AdaptiveRsiMomentumStrategyConfig(
            instrument_id=InstrumentId.from_str("SOLUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("SOLUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            rsi_period=14,
            rsi_overbought=70.0,
            rsi_oversold=30.0,
            stop_loss_pct=0.2,
            take_profit_pct=0.6,
            initial_capital=10000.0,
            leverage=1.0,
            order_fraction=0.1,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
            warmup_days=14,
        )
        self.assertIsInstance(AdaptiveRsiMomentumStrategy(config), Strategy)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        package_path = Path(__file__).parents[1]
        preset = json.loads((package_path / "configs" / "default.json").read_text(encoding="utf-8"))
        strategy_values = dict(preset["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = AdaptiveRsiMomentumStrategyConfig(**strategy_values)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.rsi_oversold, config.rsi_overbought)
        self.assertGreaterEqual(config.warmup_days, config.rsi_period)

    def test_signal_direction_and_inclusive_thresholds_match_source(self) -> None:
        self.assertEqual(source_signals(rsi=30.0, oversold=30.0, overbought=70.0), (True, False))
        self.assertEqual(source_signals(rsi=70.0, oversold=30.0, overbought=70.0), (False, True))
        self.assertEqual(source_signals(rsi=50.0, oversold=30.0, overbought=70.0), (False, False))

    def test_exit_prices_match_source_close_relative_formulas(self) -> None:
        self.assertEqual(
            exit_prices(
                side=OrderSide.BUY,
                reference_close=100.0,
                stop_loss_pct=0.2,
                take_profit_pct=0.6,
            ),
            (99.8, 100.6),
        )
        short_stop, short_target = exit_prices(
            side=OrderSide.SELL,
            reference_close=100.0,
            stop_loss_pct=0.2,
            take_profit_pct=0.6,
        )
        self.assertAlmostEqual(short_stop, 100.2)
        self.assertAlmostEqual(short_target, 99.4)

    def test_exit_trigger_direction_matches_position_side(self) -> None:
        self.assertTrue(
            exit_was_reached(
                side=OrderSide.BUY,
                high=100.1,
                low=99.7,
                stop_price=99.8,
                take_profit_price=100.6,
            ),
        )
        self.assertTrue(
            exit_was_reached(
                side=OrderSide.SELL,
                high=100.1,
                low=99.3,
                stop_price=100.2,
                take_profit_price=99.4,
            ),
        )

    def test_short_target_submits_sell_when_account_is_flat(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import PropertyMock, patch

        strategy = AdaptiveRsiMomentumStrategy(
            AdaptiveRsiMomentumStrategyConfig(
                instrument_id=InstrumentId.from_str("SOLUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("SOLUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
                initial_capital=10000.0,
                leverage=1.0,
                order_fraction=0.1,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
            )
        )
        strategy.instrument = SimpleNamespace(make_qty=lambda quantity: quantity)
        strategy.position_quantity = 0.0
        strategy._last_price = 100.0
        strategy._pending_order_ids = set()
        submitted: list[dict[str, object]] = []

        def market(**kwargs):
            submitted.append(kwargs)
            return SimpleNamespace(client_order_id="short-1")

        strategy._entry_quantity = lambda price: 5.0
        with patch.object(type(strategy), "order_factory", new_callable=PropertyMock) as factory:
            factory.return_value = SimpleNamespace(market=market)
            strategy.submit_order = lambda order: None
            strategy._submit_position_target(-1.0, "SHORT")
        self.assertEqual(len(submitted), 1)
        self.assertEqual(submitted[0]["order_side"], OrderSide.SELL)
        self.assertEqual(submitted[0]["quantity"], 5.0)
        self.assertEqual(submitted[0]["tags"], ["SHORT"])

if __name__ == "__main__":
    unittest.main()
