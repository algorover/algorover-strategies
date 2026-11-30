import unittest
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.accumulation_sma_pvt_stance_flip import (
    AccumulationSmaPvtStanceFlip,
    AccumulationSmaPvtStanceFlipConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = AccumulationSmaPvtStanceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100_000,
            order_fraction=0.30,
        )
        AccumulationSmaPvtStanceFlip(config)

    def test_advance_synthetic_bars(self):
        config = AccumulationSmaPvtStanceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100_000,
            order_fraction=0.30,
            warmup_days=10,
        )
        strategy = AccumulationSmaPvtStanceFlip(config)
        bar_type = config.bar_type
        price = 100.0
        for i in range(260):
            price += 0.3
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{price - 0.1:.2f}"),
                high=Price.from_str(f"{price + 0.5:.2f}"),
                low=Price.from_str(f"{price - 0.5:.2f}"),
                close=Price.from_str(f"{price:.2f}"),
                volume=Quantity.from_str("100.0"),
                ts_event=i + 1,
                ts_init=i + 1,
            )
            strategy._advance(bar, trade=False)

    def test_long_stop_hits_close_reduce_only_position(self) -> None:
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        strategy = AccumulationSmaPvtStanceFlip(
            AccumulationSmaPvtStanceFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=bar_type,
                initial_capital=100_000,
                order_fraction=0.30,
                stop_loss_pct=5.0,
                max_hold_bars=100,
            ),
        )
        strategy.instrument = object()
        strategy._has_pending = lambda: False
        strategy._advance = lambda bar, trade=True: (False, False)
        strategy._entry_price = 100.0
        strategy._hold_bars = 1
        closed: list[tuple[object, dict[str, object]]] = []
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append((instrument_id, kwargs))
        bar = Bar(
            bar_type=bar_type,
            open=Price.from_str("94.00"),
            high=Price.from_str("94.50"),
            low=Price.from_str("93.50"),
            close=Price.from_str("94.00"),
            volume=Quantity.from_str("100.0"),
            ts_event=1,
            ts_init=1,
        )
        portfolio = SimpleNamespace(
            is_net_long=lambda _instrument_id: True,
            is_net_short=lambda _instrument_id: False,
        )
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio:
            mocked_portfolio.return_value = portfolio
            strategy.on_bar(bar)
        self.assertEqual(closed, [(strategy.config.instrument_id, {"reduce_only": True})])
        self.assertEqual(strategy._entry_price, 0.0)


if __name__ == "__main__":
    unittest.main()
