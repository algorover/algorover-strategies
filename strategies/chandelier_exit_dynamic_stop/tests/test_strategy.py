import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.chandelier_exit_dynamic_stop import (
    ChandelierExitDynamicStop,
    ChandelierExitDynamicStopConfig,
)
from strategies.chandelier_exit_dynamic_stop.strategy import (
    _ChandelierExit,
    _bracket_prices,
)


class ChandelierExitDynamicStopTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = ChandelierExitDynamicStopConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"
            ),
            atr_period=22,
            atr_multiplier=3.0,
            use_close=True,
            risk_reward_ratio=1,
        )
        strategy = ChandelierExitDynamicStop(config)
        self.assertEqual(strategy._indicator.atr_period, 22)
        self.assertEqual(strategy._indicator.atr_multiplier, 3.0)
        self.assertTrue(strategy._indicator.use_close)
        self.assertEqual(int(config.risk_reward_ratio), 1)

    def test_direction_flips_both_ways(self):
        indicator = _ChandelierExit(
            atr_period=2,
            atr_multiplier=1.0,
            use_close=True,
        )
        signals = [
            indicator.update(high=11.0, low=9.0, close=10.0),
            indicator.update(high=11.0, low=9.0, close=10.0),
            indicator.update(high=8.0, low=6.0, close=7.0),
            indicator.update(high=12.0, low=10.0, close=11.0),
        ]
        self.assertFalse(signals[1].changed)
        self.assertEqual((signals[2].direction, signals[2].changed), (-1, True))
        self.assertEqual((signals[3].direction, signals[3].changed), (1, True))

    def test_bracket_prices_preserve_direction_and_reward_ratio(self):
        self.assertEqual(
            _bracket_prices(
                side=OrderSide.BUY,
                entry_price=100.0,
                atr_distance=6.0,
                risk_reward_ratio=2,
            ),
            (94.0, 112.0),
        )
        self.assertEqual(
            _bracket_prices(
                side=OrderSide.SELL,
                entry_price=100.0,
                atr_distance=6.0,
                risk_reward_ratio=2,
            ),
            (106.0, 88.0),
        )

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = ChandelierExitDynamicStopConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            atr_period=strategy_values["atr_period"],
            atr_multiplier=strategy_values["atr_multiplier"],
            use_close=strategy_values["use_close"],
            risk_reward_ratio=strategy_values["risk_reward_ratio"],
            order_fraction=strategy_values["order_fraction"],
            initial_capital=strategy_values["initial_capital"],
            leverage=strategy_values["leverage"],
            max_equivalent_leverage=strategy_values["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy_values["max_total_exposure_fraction"],
            warmup_days=strategy_values["warmup_days"],
        )
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertGreaterEqual(int(config.warmup_days) * 24, int(config.atr_period))
        self.assertGreater(float(config.order_fraction), 0.0)


if __name__ == "__main__":
    unittest.main()
