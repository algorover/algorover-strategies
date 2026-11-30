import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.ehlers_fisher_stochastic_rvi import EhlersFisherStochasticRvi
from strategies.ehlers_fisher_stochastic_rvi import EhlersFisherStochasticRviConfig
from strategies.ehlers_fisher_stochastic_rvi.strategy import EhlersFisherState
from strategies.ehlers_fisher_stochastic_rvi.strategy import crossover_action
from strategies.ehlers_fisher_stochastic_rvi.strategy import should_close_losing_position
from strategies.ehlers_fisher_stochastic_rvi.strategy import update_signed_fill


class EhlersFisherStochasticRviTest(unittest.TestCase):
    def test_package_exports_exactly_one_strategy_pair(self) -> None:
        self.assertEqual(
            __import__("strategies.ehlers_fisher_stochastic_rvi", fromlist=["__all__"]).__all__,
            ["EhlersFisherStochasticRvi", "EhlersFisherStochasticRviConfig"],
        )
        self.assertTrue(issubclass(EhlersFisherStochasticRviConfig, StrategyConfig))
        self.assertTrue(issubclass(EhlersFisherStochasticRvi, Strategy))

    def test_source_defaults_are_preserved_by_explicit_config(self) -> None:
        config = EhlersFisherStochasticRviConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(config.length, 10)
        self.assertTrue(config.opposite_trade)
        self.assertEqual(config.order_fraction, 1.0)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        EhlersFisherStochasticRviConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            length=strategy["length"],
            opposite_trade=strategy["opposite_trade"],
            initial_capital=strategy["initial_capital"],
            order_fraction=strategy["order_fraction"],
            stop_loss_pct=strategy["stop_loss_pct"],
            warmup_days=strategy["warmup_days"],
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(strategy["instrument_id"], market["instrument_id"])
        self.assertEqual(strategy["bar_type"], market["bar_type"])
        self.assertTrue(strategy["bar_type"].startswith(strategy["instrument_id"] + "-"))

    def test_marketplace_uses_assigned_slug(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        marketplace = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(marketplace["slug"], "ehlers-fisher-stochastic-rvi")

    def test_opposite_trade_reverses_crossover_directions(self) -> None:
        self.assertEqual(crossover_action(0.7, 0.8, -1.0, True), "long")
        self.assertEqual(crossover_action(-0.7, -0.8, 1.0, True), "short")
        self.assertEqual(crossover_action(0.7, 0.8, -1.0, False), "short")
        self.assertEqual(crossover_action(-0.7, -0.8, 1.0, False), "long")
        self.assertIsNone(crossover_action(0.5, 0.4, 0.6, True))

    def test_indicator_warmup_and_flat_range_are_deterministic(self) -> None:
        state = EhlersFisherState(10)
        outputs = [state.update(100.0, 101.0, 99.0, 100.0) for _ in range(25)]
        self.assertTrue(all(value is None for value in outputs[:-1]))
        self.assertAlmostEqual(outputs[-1], -1.0025198531675172)
        self.assertIsNone(state.action(True))

    def test_fill_tracking_through_reversal(self) -> None:
        quantity, price = update_signed_fill(0.0, 0.0, 2.0, 100.0)
        self.assertEqual((quantity, price), (2.0, 100.0))
        quantity, price = update_signed_fill(quantity, price, -3.0, 90.0)
        self.assertEqual((quantity, price), (-1.0, 90.0))
        quantity, price = update_signed_fill(quantity, price, 1.0, 95.0)
        self.assertEqual((quantity, price), (0.0, 0.0))

    def test_losing_position_exit_is_strictly_after_eight_bars(self) -> None:
        self.assertFalse(should_close_losing_position(-1.0, 8))
        self.assertTrue(should_close_losing_position(-1.0, 9))
        self.assertFalse(should_close_losing_position(0.0, 9))


if __name__ == "__main__":
    unittest.main()
