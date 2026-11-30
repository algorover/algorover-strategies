import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ehlers_stochastic_cyber_cycle import EhlersStochasticCyberCycle
from strategies.ehlers_stochastic_cyber_cycle import EhlersStochasticCyberCycleConfig
from strategies.ehlers_stochastic_cyber_cycle.strategy import _CyberCycleState
from strategies.ehlers_stochastic_cyber_cycle.strategy import _entry_signal
from strategies.ehlers_stochastic_cyber_cycle.strategy import _should_close_losing_position


class EhlersStochasticCyberCycleTests(unittest.TestCase):
    def make_strategy(self) -> EhlersStochasticCyberCycle:
        config = EhlersStochasticCyberCycleConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL",
            ),
            alpha=0.07,
            lag=9,
            stochastic_length=8,
            opposite_trade=True,
            order_fraction=1.0,
            warmup_days=1,
        )
        return EhlersStochasticCyberCycle(config)

    def test_fmz_defaults_construct_explicitly(self) -> None:
        strategy = self.make_strategy()
        self.assertEqual(strategy.config.alpha, 0.07)
        self.assertEqual(strategy.config.lag, 9)
        self.assertEqual(strategy.config.stochastic_length, 8)
        self.assertTrue(strategy.config.opposite_trade)
        self.assertEqual(strategy.config.order_fraction, 1.0)

    def test_opposite_trade_reverses_turn_entries(self) -> None:
        self.assertEqual(_entry_signal(2.0, 1.0, 1.0, False), 1)
        self.assertEqual(_entry_signal(2.0, 1.0, 1.0, True), -1)
        self.assertEqual(_entry_signal(0.0, 1.0, 1.0, False), -1)
        self.assertEqual(_entry_signal(0.0, 1.0, 1.0, True), 1)
        self.assertEqual(_entry_signal(2.0, 1.0, 0.0, True), 0)

    def test_cycle_uses_source_bootstrap_until_seventh_lag_is_available(self) -> None:
        state = _CyberCycleState(alpha=0.07, stochastic_length=8)
        for source in range(1, 11):
            state.update(float(source * source), opposite_trade=True)
        cycles = list(state.cycles)
        self.assertEqual(len(cycles), 8)
        self.assertAlmostEqual(cycles[-2], 0.5)
        self.assertNotAlmostEqual(cycles[-1], 0.5)

    def test_losing_exit_requires_more_than_eight_bars(self) -> None:
        self.assertFalse(_should_close_losing_position(-1.0, 8))
        self.assertTrue(_should_close_losing_position(-1.0, 9))
        self.assertFalse(_should_close_losing_position(0.0, 9))
        self.assertFalse(_should_close_losing_position(1.0, 10))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy_config = payload["strategy"]
        market = payload["backtest"]["markets"][0]

        config = EhlersStochasticCyberCycleConfig(
            instrument_id=InstrumentId.from_str(strategy_config["instrument_id"]),
            bar_type=BarType.from_str(strategy_config["bar_type"]),
            alpha=strategy_config["alpha"],
            lag=strategy_config["lag"],
            stochastic_length=strategy_config["stochastic_length"],
            opposite_trade=strategy_config["opposite_trade"],
            initial_capital=strategy_config["initial_capital"],
            order_fraction=strategy_config["order_fraction"],
            stop_loss_pct=strategy_config["stop_loss_pct"],
            warmup_days=strategy_config["warmup_days"],
        )
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(payload["backtest"]["days"], 90)
        self.assertFalse(payload["backtest"]["download"])


if __name__ == "__main__":
    unittest.main()
