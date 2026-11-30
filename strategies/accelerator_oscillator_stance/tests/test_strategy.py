import unittest
from datetime import datetime
from datetime import timezone
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price
from nautilus_trader.model.objects import Quantity

from strategies.accelerator_oscillator_stance import (
    AcceleratorOscillatorStance,
    AcceleratorOscillatorStanceConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _make_bar(close: float, *, index: int) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 86_400_000_000_000
    price = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=BAR_TYPE,
        open=price,
        high=price,
        low=price,
        close=price,
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = AcceleratorOscillatorStanceConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=100_000,
            order_fraction=0.30,
        )
        strategy = AcceleratorOscillatorStance(config)
        self.assertEqual(strategy.config.length_slow, 34)

    def test_historical_advance_updates_sticky_stance(self):
        config = AcceleratorOscillatorStanceConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=100_000,
            order_fraction=0.30,
        )
        strategy = AcceleratorOscillatorStance(config)
        closes = [100.0 + i for i in range(50)] + [149.0 - i * 3.0 for i in range(10)]
        for index, close in enumerate(closes, start=1):
            strategy._advance(_make_bar(close, index=index), trade=False)
        self.assertEqual(strategy._stance, -1)
        pos_sig = strategy._advance(_make_bar(122.0, index=len(closes) + 1), trade=True)
        self.assertEqual(pos_sig, -1)

    def test_long_stop_hits_close_reduce_only_position(self) -> None:
        strategy = AcceleratorOscillatorStance(
            AcceleratorOscillatorStanceConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                initial_capital=100_000,
                order_fraction=0.30,
                stop_loss_pct=5.0,
                max_hold_bars=100,
            ),
        )
        strategy.instrument = object()
        strategy._has_pending = lambda: False
        strategy._advance = lambda bar, trade=True: 1
        strategy._entry_price = 100.0
        strategy._hold_bars = 1
        closed: list[tuple[object, dict[str, object]]] = []
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append((instrument_id, kwargs))
        portfolio = SimpleNamespace(
            is_net_long=lambda _instrument_id: True,
            is_net_short=lambda _instrument_id: False,
        )
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio:
            mocked_portfolio.return_value = portfolio
            strategy.on_bar(_make_bar(94.0, index=1))
        self.assertEqual(closed, [(strategy.config.instrument_id, {"reduce_only": True})])
        self.assertEqual(strategy._entry_price, 0.0)


if __name__ == "__main__":
    unittest.main()
