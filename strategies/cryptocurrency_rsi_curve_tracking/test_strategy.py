from __future__ import annotations

import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from strategies.cryptocurrency_rsi_curve_tracking import CryptocurrencyRSICurveTracking
from strategies.cryptocurrency_rsi_curve_tracking import CryptocurrencyRSICurveTrackingConfig
from strategies.cryptocurrency_rsi_curve_tracking.strategy import _PineSignalState


class CryptocurrencyRSICurveTrackingTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = CryptocurrencyRSICurveTrackingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.strategy = CryptocurrencyRSICurveTracking(self.config)

    def test_defaults_match_fmz_source(self) -> None:
        self.assertEqual(self.config.period, 100)
        self.assertEqual(self.config.buy_zone, 49.0)
        self.assertEqual(self.config.sell_zone, 50.0)
        self.assertEqual(self.config.order_fraction, 1.0)
        self.assertEqual(self.config.leverage, 2.5)
        self.assertEqual(self.config.stop_loss_ratio, 0.2)
        self.assertEqual(self.config.take_profit_ratio, 1.0)

    def test_signal_direction_requires_matching_volatility_state(self) -> None:
        state = _PineSignalState(period=2, buy_zone=49.0, sell_zone=50.0)
        state.previous_close = 100.0
        state.previous_volume_rsi = 50.0
        state.up_wima = 1.0
        state.down_wima = 1.0
        state.position_state = 1
        self.assertEqual(state.update(101.0, 2.0), (True, False))

        state.previous_volume_rsi = 49.0
        state.up_wima = 1.0
        state.down_wima = 1.0
        state.position_state = -1
        self.assertEqual(state.update(100.0, 2.0), (False, True))

    def test_exit_prices_preserve_source_ratios(self) -> None:
        self.assertEqual(self.strategy._exit_prices(1000.0), (2000.0, 800.0))

    def test_discovery_exports_exact_concrete_classes(self) -> None:
        descriptor = resolve_strategy("cryptocurrency_rsi_curve_tracking", strategies_root=Path(__file__).resolve().parents[1])
        self.assertEqual(
            descriptor.strategy_path,
            "strategies.cryptocurrency_rsi_curve_tracking.strategy:CryptocurrencyRSICurveTracking",
        )
        self.assertEqual(
            descriptor.config_path,
            "strategies.cryptocurrency_rsi_curve_tracking.strategy:CryptocurrencyRSICurveTrackingConfig",
        )


if __name__ == "__main__":
    unittest.main()
