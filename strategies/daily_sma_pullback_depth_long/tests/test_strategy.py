import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.daily_sma_pullback_depth_long import DailySmaPullbackDepthLong, DailySmaPullbackDepthLongConfig


def _bar(bar_type: BarType, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 50:.2f}"),
        low=Price.from_str(f"{close - 50:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = DailySmaPullbackDepthLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            ma_length_1=20,
            ma_length_2=5,
        )
        strategy = DailySmaPullbackDepthLong(config)
        self.assertEqual(strategy.config.too_deep_pct, 0.27)

    def test_advance_numeric_path(self) -> None:
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        config = DailySmaPullbackDepthLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=bar_type,
            ma_length_1=10,
            ma_length_2=5,
        )
        strategy = DailySmaPullbackDepthLong(config)
        close = 50000.0
        for index in range(20):
            close += 100.0 if index % 3 else -80.0
            result = strategy._advance(_bar(bar_type, close, index), trade=False)
            if index >= 15:
                self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace
from unittest.mock import Mock


def test_exit_latch_retries_and_preserves_stop_reference():
    strategy=SimpleNamespace(instrument=object(),signal_bar_type='bar',config=SimpleNamespace(instrument_id='id'),
        portfolio=SimpleNamespace(is_net_long=lambda _:True),_advance=Mock(return_value={'buy':False,'exit':True}),
        _exit_pending=False,_buy_price=100,close_all_positions=Mock(),_has_pending=lambda:True)
    bar=SimpleNamespace(bar_type='bar')
    DailySmaPullbackDepthLong.on_bar(strategy,bar)
    assert strategy._exit_pending and strategy._buy_price==100
    strategy._advance.return_value=None
    DailySmaPullbackDepthLong.on_bar(strategy,bar)
    assert strategy.close_all_positions.call_count==2
