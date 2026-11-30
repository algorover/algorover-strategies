import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.multi_target_ema_cross_tp_long import (
    MultiTargetEmaCrossTpLong,
    MultiTargetEmaCrossTpLongConfig,
)


def _bar(bar_type: BarType, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = MultiTargetEmaCrossTpLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            ema_length=10,
        )
        self.strategy = MultiTargetEmaCrossTpLong(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.stop_loss_pct, 7.0)

    def test_partial_close_targets_entry_third(self) -> None:
        self.strategy._entry_qty = 0.9
        seen: list[float] = []

        class FakeInstrument:
            def make_qty(self, raw: float, round_down: bool = True):
                seen.append(raw)
                raise ValueError("stop before submit")

        self.strategy.instrument = FakeInstrument()
        self.strategy._partial_close_one_third()
        self.assertEqual(seen, [0.3])

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(30):
            close += 400.0 if index % 2 == 0 else -350.0
            bar = _bar(
                self.bar_type,
                high=close + 500.0,
                low=close - 500.0,
                close=close,
                ts=index * 86_400_000_000_000,
            )
            self.strategy._advance(bar, trade=False)
        self.assertTrue(self.strategy._ema.initialized)


if __name__ == "__main__":
    unittest.main()
