import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.two_stage_breakout import TwoStageBreakout
from strategies.two_stage_breakout import TwoStageBreakoutConfig


class TwoStageBreakoutTests(unittest.TestCase):
    def _strategy(self) -> TwoStageBreakout:
        config = TwoStageBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"
            ),
            stop_loss_pips=200,
            take_profit_pips=400,
            trigger_percentage_1=0.25,
            trigger_percentage_2=0.35,
            order_fraction=0.30,
        )
        self.assertEqual(config.stop_loss_pips, 200)
        self.assertEqual(config.take_profit_pips, 400)
        return TwoStageBreakout(config)

    def test_source_defaults_and_contrarian_primary_signals(self):
        strategy = self._strategy()
        self.assertEqual(
            strategy._signals(0.25, None),
            (OrderSide.SELL, None),
        )
        self.assertEqual(
            strategy._signals(-0.25, None),
            (OrderSide.BUY, None),
        )

    def test_stage_two_preserves_existing_position_side(self):
        strategy = self._strategy()
        self.assertEqual(
            strategy._signals(-0.35, OrderSide.SELL),
            (OrderSide.BUY, OrderSide.SELL),
        )
        self.assertEqual(
            strategy._signals(0.35, OrderSide.BUY),
            (OrderSide.SELL, OrderSide.BUY),
        )

    def test_pip_brackets_preserve_long_and_short_exit_directions(self):
        long_prices = TwoStageBreakout._bracket_prices(
            entry=100.0,
            tick_size=0.01,
            stop_loss_pips=200,
            take_profit_pips=400,
            side=OrderSide.BUY,
        )
        short_prices = TwoStageBreakout._bracket_prices(
            entry=100.0,
            tick_size=0.01,
            stop_loss_pips=200,
            take_profit_pips=400,
            side=OrderSide.SELL,
        )
        self.assertEqual(long_prices, (98.0, 104.0))
        self.assertEqual(short_prices, (102.0, 96.0))

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        instrument_id = InstrumentId.from_str(strategy_data["instrument_id"])
        bar_type = BarType.from_str(strategy_data["bar_type"])
        config = TwoStageBreakoutConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            stop_loss_pips=strategy_data["stop_loss_pips"],
            take_profit_pips=strategy_data["take_profit_pips"],
            trigger_percentage_1=strategy_data["trigger_percentage_1"],
            trigger_percentage_2=strategy_data["trigger_percentage_2"],
            order_fraction=strategy_data["order_fraction"],
        )
        self.assertTrue(str(bar_type).startswith(f"{instrument_id}-"))
        self.assertLessEqual(config.trigger_percentage_1, config.trigger_percentage_2)
        self.assertGreater(config.order_fraction, 0.0)
        self.assertLessEqual(config.order_fraction, config.max_total_exposure_fraction)


if __name__ == "__main__":
    unittest.main()
