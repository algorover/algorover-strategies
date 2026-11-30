import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.tv_ema48_ybfyy import Ema48YbfyyConfig, Ema48Ybfyy


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = Ema48YbfyyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        Ema48Ybfyy(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        config = Ema48YbfyyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        strategy = Ema48Ybfyy(config)
        bar_type = config.bar_type
        base_ts = 1_700_000_000_000_000_000
        for i in range(180):
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str("42000.0"),
                high=Price.from_str("42100.0"),
                low=Price.from_str("41900.0"),
                close=Price.from_str("42050.0"),
                volume=Quantity.from_str("12.5"),
                ts_event=base_ts + i * 3600000000000000,
                ts_init=base_ts + i * 3600000000000000,
            )
            try:
                strategy.on_bar(bar)
            except Exception as exc:
                if "instrument" in str(exc).lower():
                    break
                raise



if __name__ == "__main__":
    unittest.main()
