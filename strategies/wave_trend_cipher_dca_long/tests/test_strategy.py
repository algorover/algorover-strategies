import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.wave_trend_cipher_dca_long import WaveTrendCipherDcaLong, WaveTrendCipherDcaLongConfig

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
MONTH_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-MONTH-LAST-EXTERNAL")


def _bar(bar_type: BarType, close: float, index: int) -> Bar:
    ts = int(datetime(2024, 6, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 3_600_000_000_000
    px = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=bar_type,
        open=px,
        high=Price.from_str(f"{close + 100:.2f}"),
        low=Price.from_str(f"{close - 100:.2f}"),
        close=px,
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = WaveTrendCipherDcaLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        self.assertEqual(WaveTrendCipherDcaLong(config).config.notional_fraction, 0.30)

    def test_advance_smoke(self):
        strategy = WaveTrendCipherDcaLong(
            WaveTrendCipherDcaLongConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
            ),
        )
        n = 300 if "wave_trend_cipher_dca_long" == "bbp_zscore_vol_mult_tp_flip" else 90
        for i in range(n):
            strategy._advance(_bar(BAR_TYPE, 50000.0 + i, i), trade=False)

    def test_weekly_monthly_smoke(self):
        strategy = WaveTrendCipherDcaLong(
            WaveTrendCipherDcaLongConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
            ),
        )
        strategy._update_weekly_ao(_bar(BAR_TYPE, 50000.0, 0))
        strategy._update_monthly_ao(_bar(MONTH_TYPE, 50000.0, 0))


if __name__ == "__main__":
    unittest.main()
