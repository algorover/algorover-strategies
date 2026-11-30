from __future__ import annotations

from datetime import date
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch
import unittest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity

from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from strategies.bollinger_bands_mean_reversion_dynamic_support import BollingerMeanReversionConfig
from strategies.bollinger_bands_mean_reversion_dynamic_support import BollingerMeanReversionStrategy
from strategies.bollinger_bands_mean_reversion_dynamic_support.strategy import SimpleMovingAverage
from strategies.bollinger_bands_mean_reversion_dynamic_support.strategy import crossed_above
from strategies.bollinger_bands_mean_reversion_dynamic_support.strategy import crossed_below
from strategies.bollinger_bands_mean_reversion_dynamic_support.strategy import should_close_long


class SourceSignalTest(unittest.TestCase):
    def test_sma_uses_exact_source_period(self) -> None:
        indicator = SimpleMovingAverage(period=3)
        indicator.update(1.0)
        indicator.update(2.0)
        self.assertIsNone(indicator.value)
        indicator.update(6.0)
        self.assertEqual(indicator.value, 3.0)

    def test_middle_band_crosses_match_pine_semantics(self) -> None:
        self.assertTrue(
            crossed_above(
                previous_close=99.0,
                close=101.0,
                previous_basis=100.0,
                basis=100.0,
            ),
        )
        self.assertTrue(
            crossed_below(
                previous_close=101.0,
                close=99.0,
                previous_basis=100.0,
                basis=100.0,
            ),
        )

    def test_dynamic_support_exit_waits_until_later_day(self) -> None:
        entry_date = date(2026, 5, 14)
        self.assertFalse(
            should_close_long(
                crossed_middle_down=True,
                close=100.0,
                average_entry_price=100.0,
                stop_loss_pct=0.02,
                entry_date=entry_date,
                bar_date=entry_date,
            ),
        )
        self.assertTrue(
            should_close_long(
                crossed_middle_down=True,
                close=100.0,
                average_entry_price=100.0,
                stop_loss_pct=0.02,
                entry_date=entry_date,
                bar_date=date(2026, 5, 15),
            ),
        )

    def test_emergency_stop_can_close_on_entry_day(self) -> None:
        entry_date = date(2026, 5, 14)
        self.assertTrue(
            should_close_long(
                crossed_middle_down=False,
                close=97.99,
                average_entry_price=100.0,
                stop_loss_pct=0.02,
                entry_date=entry_date,
                bar_date=entry_date,
            ),
        )
        self.assertFalse(
            should_close_long(
                crossed_middle_down=False,
                close=98.0,
                average_entry_price=100.0,
                stop_loss_pct=0.02,
                entry_date=entry_date,
                bar_date=entry_date,
            ),
        )


class PackageContractTest(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        import strategies.bollinger_bands_mean_reversion_dynamic_support as package

        self.assertEqual(
            package.__all__,
            ["BollingerMeanReversionConfig", "BollingerMeanReversionStrategy"],
        )

    def test_local_discovery_resolves_strategy(self) -> None:
        descriptor = resolve_strategy("bollinger_bands_mean_reversion_dynamic_support", strategies_root=Path(__file__).resolve().parents[1])
        self.assertIs(descriptor.config_cls, BollingerMeanReversionConfig)
        self.assertIs(descriptor.strategy_cls, BollingerMeanReversionStrategy)

    def test_managed_entry_sizing_counts_gross_and_reserved_exposure(self) -> None:
        strategy = BollingerMeanReversionStrategy(
            BollingerMeanReversionConfig(
                instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
                initial_capital=100000.0, leverage=10.0, order_fraction=0.003,
                max_total_exposure_fraction=0.003, max_equivalent_leverage=10.0,
            ),
        )
        strategy.instrument = SimpleNamespace(
            multiplier=1.0, min_quantity=None, min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        output = StringIO()
        with (
            patch("strategies.bollinger_bands_mean_reversion_dynamic_support.strategy.sizing_snapshot", return_value=(100000.0, 0.0, 0.0)),
            redirect_stdout(output),
        ):
            quantity = strategy._position_quantity(1000.0)
        self.assertEqual(quantity.as_double(), 3.0)


if __name__ == "__main__":
    unittest.main()
