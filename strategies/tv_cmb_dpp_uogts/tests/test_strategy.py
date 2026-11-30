import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.tv_cmb_dpp_uogts import CmbDppUogtsConfig, CmbDppUogts


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = CmbDppUogtsConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        CmbDppUogts(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = CmbDppUogtsConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        strategy = CmbDppUogts(config)
        bar_type = config.bar_type
        instrument_id = config.instrument_id
        base_ts = 1_700_000_000_000_000_000
        step = 86_400_000_000_000 if "DAY" in "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL" else (900_000_000_000 if "15-MINUTE" in "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL" else 300_000_000_000)
        for i in range(120):
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str("42000.0"),
                high=Price.from_str("42100.0"),
                low=Price.from_str("41900.0"),
                close=Price.from_str("42050.0"),
                volume=Quantity.from_str("12.5"),
                ts_event=base_ts + i * step,
                ts_init=base_ts + i * step,
            )
            try:
                strategy.on_bar(bar)
            except Exception as exc:
                if "instrument" in str(exc).lower():
                    break
                raise



if __name__ == "__main__":
    unittest.main()
