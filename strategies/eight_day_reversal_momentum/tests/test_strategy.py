import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.eight_day_reversal_momentum import EightDayReversalMomentum
from strategies.eight_day_reversal_momentum import EightDayReversalMomentumConfig
from strategies.eight_day_reversal_momentum.strategy import _SignalState


class EightDayReversalMomentumTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = EightDayReversalMomentumConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            sma_period=5,
            run_length=8,
            trade_size=1.0,
            warmup_days=1,
        )
        strategy = EightDayReversalMomentum(config)
        self.assertEqual(strategy.config.sma_period, 5)
        self.assertEqual(strategy.config.run_length, 8)

    def test_signal_mirrors_pine_barssince_direction(self) -> None:
        buy_state = _SignalState(run_length=8)
        buy_state.update(99.0, 100.0)
        for _ in range(8):
            self.assertEqual(buy_state.update(101.0, 100.0), (False, False))
        self.assertEqual(buy_state.update(99.0, 100.0), (True, False))

        sell_state = _SignalState(run_length=8)
        sell_state.update(101.0, 100.0)
        for _ in range(8):
            self.assertEqual(sell_state.update(99.0, 100.0), (False, False))
        self.assertEqual(sell_state.update(101.0, 100.0), (False, True))

    def test_current_bar_does_not_replace_previous_trigger(self) -> None:
        state = _SignalState(run_length=2)
        state.update(99.0, 100.0)
        state.update(101.0, 100.0)
        self.assertEqual(state.update(101.0, 100.0), (False, False))
        self.assertEqual(state.update(99.0, 100.0), (True, False))

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = EightDayReversalMomentumConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            sma_period=strategy_data["sma_period"],
            run_length=strategy_data["run_length"],
            trade_size=strategy_data["trade_size"],
            warmup_days=strategy_data["warmup_days"],
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days, 0)


if __name__ == "__main__":
    unittest.main()
