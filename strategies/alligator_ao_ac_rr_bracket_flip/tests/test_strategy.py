import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.alligator_ao_ac_rr_bracket_flip import (
    AlligatorAoAcRrBracketFlip,
    AlligatorAoAcRrBracketFlipConfig,
)


def _bar(bar_type: BarType, open_: float, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("200.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = AlligatorAoAcRrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            jaw_length=8,
            teeth_length=5,
            lips_length=4,
            jaw_offset=3,
            teeth_offset=2,
            lips_offset=2,
            swing_lookback=5,
        )
        self.strategy = AlligatorAoAcRrBracketFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.risk_reward_ratio, 2.0)

    def test_advance_numeric_path(self) -> None:
        close = 55000.0
        last = None
        for index in range(80):
            close += 100.0 if index % 2 else -60.0
            bar = _bar(
                self.bar_type,
                open_=close - 40.0,
                high=close + 150.0,
                low=close - 150.0,
                close=close,
                ts=index,
            )
            last = self.strategy._advance(bar, trade=False)
        self.assertIsNotNone(last)


if __name__ == "__main__":
    unittest.main()
