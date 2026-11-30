import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.dema_tema_crossover as strategy_package
from strategies.dema_tema_crossover import DemaTemaCrossover
from strategies.dema_tema_crossover import DemaTemaCrossoverConfig
from strategies.dema_tema_crossover.strategy import _Dema
from strategies.dema_tema_crossover.strategy import _Tema
from strategies.dema_tema_crossover.strategy import _crossed_above
from strategies.dema_tema_crossover.strategy import _crossed_below


class DemaTemaCrossoverTests(unittest.TestCase):
    def test_config_preserves_fmz_defaults(self):
        config = DemaTemaCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        )

        strategy = DemaTemaCrossover(config)

        self.assertEqual(strategy.config.dema_length, 10)
        self.assertEqual(strategy.config.tema_length, 8)
        self.assertEqual(strategy.config.warmup_days, 5)

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(strategy_package, name) for name in strategy_package.__all__]

        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(configs, [DemaTemaCrossoverConfig])
        self.assertEqual(strategies, [DemaTemaCrossover])

    def test_dema_matches_formula_after_initialization(self):
        indicator = _Dema(2)
        values = [indicator.update(value) for value in (1.0, 2.0, 3.0, 4.0)]

        self.assertIsNone(values[0])
        self.assertAlmostEqual(values[-1], 3.9382716049382713)

    def test_tema_matches_formula_after_initialization(self):
        indicator = _Tema(2)
        values = [indicator.update(value) for value in (1.0, 2.0, 3.0, 4.0)]

        self.assertIsNone(values[0])
        self.assertAlmostEqual(values[-1], 4.078189300411522)

    def test_crosses_preserve_pine_equality_semantics(self):
        self.assertTrue(_crossed_above(1.0, 1.0, 2.0, 1.0))
        self.assertTrue(_crossed_below(1.0, 1.0, 0.0, 1.0))
        self.assertFalse(_crossed_above(1.0, 0.0, 2.0, 1.0))
        self.assertFalse(_crossed_below(0.0, 1.0, 0.0, 1.0))


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace
from unittest.mock import Mock


def test_holding_limit_precedes_unready_cross_and_pending():
    obj=SimpleNamespace(config=SimpleNamespace(instrument_id='id',max_hold_bars=84),
        signal_bar_type='bar',instrument=object(),_previous_dema=None,_previous_tema=None,
        _update=Mock(return_value=(0,0,False)),_held_bars=83,
        portfolio=SimpleNamespace(is_flat=lambda _:False),cancel_all_orders=Mock(),close_all_positions=Mock(),
        _has_pending_orders=lambda:True,_flip=Mock())
    obj._holding_limit_reached=lambda:DemaTemaCrossover._holding_limit_reached(obj)
    DemaTemaCrossover.on_bar(obj,SimpleNamespace(bar_type='bar'))
    obj.close_all_positions.assert_called_once_with('id',reduce_only=True)
    obj._flip.assert_not_called()
