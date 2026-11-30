import unittest
from datetime import datetime
from datetime import timezone

from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price
from nautilus_trader.model.objects import Quantity

from strategies.loft_kalman_martingale_multi_tp_flip import (
    LoftKalmanMartingaleMultiTpFlip,
    LoftKalmanMartingaleMultiTpFlipConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _make_bar(close: float, *, index: int) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 86_400_000_000_000
    px = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=BAR_TYPE,
        open=px,
        high=px,
        low=px,
        close=px,
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = LoftKalmanMartingaleMultiTpFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = LoftKalmanMartingaleMultiTpFlip(config)
        self.assertEqual(strategy.config.kalman_gain, 100.0)

    def test_kalman_update_path(self):
        config = LoftKalmanMartingaleMultiTpFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = LoftKalmanMartingaleMultiTpFlip(config)
        for index, close in enumerate([100.0 + i for i in range(25)], start=1):
            strategy._update_kalman(close)
        self.assertIsNotNone(strategy._kf)


if __name__ == "__main__":
    unittest.main()
