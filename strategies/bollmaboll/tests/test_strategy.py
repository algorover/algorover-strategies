import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.bollmaboll.strategy import BollMABollStrategyConfig
from strategies.bollmaboll.strategy import _Action
from strategies.bollmaboll.strategy import _BollMABollSignalState
from strategies.bollmaboll.strategy import _IndicatorSnapshot
from strategies.bollmaboll.strategy import _Signal
from strategies.bollmaboll.strategy import _actions_for_signal


class BollMABollStrategyTest(unittest.TestCase):
    def setUp(self) -> None:
        self.instrument_id = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
        self.bar_type = BarType.from_str(
            "BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL",
        )

    def test_explicit_config_preserves_source_defaults(self) -> None:
        config = BollMABollStrategyConfig(
            instrument_id=self.instrument_id,
            bar_type=self.bar_type,
            initial_capital=100000.0,
            order_fraction=0.1,
            max_total_exposure_fraction=0.2,
            max_equivalent_leverage=0.25,
            band_ma_period=13,
            bollinger_period=25,
            close_ma_period=7,
        )

        self.assertEqual(config.band_ma_period, 13)
        self.assertEqual(config.bollinger_period, 25)
        self.assertEqual(config.close_ma_period, 7)
        self.assertEqual(config.rsi_period, 12)
        self.assertEqual(config.bollinger_deviation, 2.0)
        self.assertEqual(config.order_fraction, 0.1)

    def test_long_entry_uses_strict_source_direction(self) -> None:
        previous = _IndicatorSnapshot(99.0, 101.0, 100.0, 97.0, 102.0, 96.0, 98.0, 55.0)
        current = _IndicatorSnapshot(104.0, 105.0, 101.0, 96.0, 104.0, 97.0, 100.0, 61.0)

        signal = _BollMABollSignalState.evaluate(previous, current)

        self.assertTrue(signal.enter_long)
        self.assertFalse(signal.enter_short)

    def test_short_entry_uses_strict_source_direction(self) -> None:
        previous = _IndicatorSnapshot(101.0, 103.0, 100.0, 99.0, 104.0, 98.0, 102.0, 45.0)
        current = _IndicatorSnapshot(96.0, 104.0, 99.0, 94.0, 103.0, 95.0, 100.0, 39.0)

        signal = _BollMABollSignalState.evaluate(previous, current)

        self.assertFalse(signal.enter_long)
        self.assertTrue(signal.enter_short)

    def test_contracting_band_cross_exits_one_logical_unit(self) -> None:
        previous = _IndicatorSnapshot(100.0, 106.0, 101.0, 96.0, 105.0, 95.0, 100.0, 50.0)
        current = _IndicatorSnapshot(100.0, 104.0, 100.0, 96.0, 105.0, 95.0, 100.0, 50.0)
        signal = _BollMABollSignalState.evaluate(previous, current)

        actions = _actions_for_signal(signal, position_units=2)

        self.assertTrue(signal.exit_long)
        self.assertFalse(signal.exit_short)
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0].side, OrderSide.SELL)
        self.assertEqual(actions[0].unit_delta, -2)
        self.assertTrue(actions[0].reduce_only)

    def test_opposite_signal_reverses_to_one_bounded_unit(self) -> None:
        actions = _actions_for_signal(_Signal(enter_short=True), position_units=1)
        self.assertEqual(actions, (_Action(OrderSide.SELL, -2, False),))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_data = preset["strategy"]
        config = BollMABollStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            initial_capital=strategy_data["initial_capital"],
            leverage=strategy_data["leverage"],
            order_fraction=strategy_data["order_fraction"],
            max_total_exposure_fraction=strategy_data["max_total_exposure_fraction"],
            max_equivalent_leverage=strategy_data["max_equivalent_leverage"],
            band_ma_period=strategy_data["band_ma_period"],
            bollinger_period=strategy_data["bollinger_period"],
            close_ma_period=strategy_data["close_ma_period"],
            rsi_period=strategy_data["rsi_period"],
            bollinger_deviation=strategy_data["bollinger_deviation"],
            warmup_days=strategy_data["warmup_days"],
        )

        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertEqual(preset["backtest"]["markets"][0]["bar_type"], str(config.bar_type))
        self.assertGreaterEqual(config.warmup_days * 1440, config.bollinger_period + config.band_ma_period)


if __name__ == "__main__":
    unittest.main()
