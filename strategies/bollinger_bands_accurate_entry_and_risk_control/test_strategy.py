from __future__ import annotations

import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.bollinger_bands_accurate_entry_and_risk_control import (
    BollingerBandsAccurateEntryRiskControl,
)
from strategies.bollinger_bands_accurate_entry_and_risk_control import (
    BollingerBandsAccurateEntryRiskControlConfig,
)
from strategies.bollinger_bands_accurate_entry_and_risk_control.strategy import _position_action


class BollingerBandsAccurateEntryRiskControlTest(unittest.TestCase):
    def test_config_preserves_source_defaults(self) -> None:
        config = BollingerBandsAccurateEntryRiskControlConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0, leverage=1.0, order_fraction=0.3,
            max_total_exposure_fraction=0.6, max_equivalent_leverage=1.0,
        )

        self.assertEqual(config.bollinger_period, 34)
        self.assertEqual(config.deviation_multiplier, 2.0)
        self.assertEqual(config.order_fraction, 0.3)
        self.assertEqual(config.stop_loss_pct, 8.0)

    def test_breakouts_enter_from_flat(self) -> None:
        self.assertEqual(
            _position_action(
                is_long=False,
                is_short=False,
                close=111.0,
                upper=110.0,
                lower=90.0,
            ),
            "enter_long",
        )
        self.assertEqual(
            _position_action(
                is_long=False,
                is_short=False,
                close=89.0,
                upper=110.0,
                lower=90.0,
            ),
            "enter_short",
        )

    def test_opposite_breakouts_reverse_positions(self) -> None:
        self.assertEqual(
            _position_action(
                is_long=True,
                is_short=False,
                close=89.0,
                upper=110.0,
                lower=90.0,
            ),
            "reverse_to_short",
        )
        self.assertEqual(
            _position_action(
                is_long=False,
                is_short=True,
                close=111.0,
                upper=110.0,
                lower=90.0,
            ),
            "reverse_to_long",
        )

    def test_band_touches_do_not_trigger(self) -> None:
        self.assertIsNone(
            _position_action(
                is_long=False,
                is_short=False,
                close=110.0,
                upper=110.0,
                lower=90.0,
            ),
        )
        self.assertIsNone(
            _position_action(
                is_long=False,
                is_short=False,
                close=90.0,
                upper=110.0,
                lower=90.0,
            ),
        )

    def test_package_exports_exactly_one_strategy_pair(self) -> None:
        import strategies.bollinger_bands_accurate_entry_and_risk_control as package

        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]

        self.assertEqual(configs, [BollingerBandsAccurateEntryRiskControlConfig])
        self.assertEqual(strategies, [BollingerBandsAccurateEntryRiskControl])


if __name__ == "__main__":
    unittest.main()
