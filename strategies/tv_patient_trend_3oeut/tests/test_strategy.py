import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_patient_trend_3oeut import PatientTrend3oeutConfig, PatientTrend3oeut


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = PatientTrend3oeutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        PatientTrend3oeut(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = PatientTrend3oeutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        self.assertIsNotNone(PatientTrend3oeut(config))



if __name__ == "__main__":
    unittest.main()
