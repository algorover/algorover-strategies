import unittest
from datetime import datetime, timezone
from decimal import Decimal
from types import SimpleNamespace

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ma_cross_gradual_weighted_dca_long import (
    MaCrossGradualWeightedDcaLong,
    MaCrossGradualWeightedDcaLongConfig,
)
from strategies.ma_cross_gradual_weighted_dca_long.strategy import (
    _safety_price,
    _safety_step,
)


BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(close: float, index: int) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 86_400_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 50:.2f}"),
        low=Price.from_str(f"{close - 50:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_safety_step_matches_pine_first_levels(self) -> None:
        self.assertAlmostEqual(_safety_step(1, base_dev=0.004, step_scale=1.19), 0.004)
        self.assertAlmostEqual(_safety_step(2, base_dev=0.004, step_scale=1.19), 0.00876)

    def test_safety_price(self) -> None:
        price = _safety_price(100.0, 1, base_dev=0.004, step_scale=1.19)
        self.assertAlmostEqual(price, 99.6)

    def test_advance_warmup(self) -> None:
        strategy = MaCrossGradualWeightedDcaLong(
            MaCrossGradualWeightedDcaLongConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
            ),
        )
        price = 50000.0
        for i in range(1, 60):
            strategy._advance(_bar(price + i * 20, i), trade=False)
        result = strategy._advance(_bar(price + 1200, 60), trade=True)
        self.assertIsNotNone(result)


def _exit_stub(*, avg_px_open: float | None):
    closes: list[bool] = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if avg_px_open else []
    stub = SimpleNamespace(
        id="S-1",
        config=MaCrossGradualWeightedDcaLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        ),
        _anchor_close=100.0,
        # Nautilus ``Portfolio.net_position`` returns a signed Decimal, never a Position (EP-579).
        portfolio=SimpleNamespace(net_position=lambda i: Decimal("1") if positions else Decimal("0")),
        cache=SimpleNamespace(positions_open=lambda **kw: positions),
        close_all_positions=lambda i, reduce_only: closes.append(reduce_only),
    )
    return stub, closes


class ManageExitTests(unittest.TestCase):
    def _exit(self, *, avg_px_open: float | None, high: float, low: float) -> list[bool]:
        stub, closes = _exit_stub(avg_px_open=avg_px_open)
        MaCrossGradualWeightedDcaLong._manage_exit(stub, high=high, low=low)
        return closes

    def test_take_profit_from_position_record_avg_px_open(self) -> None:
        self.assertEqual(self._exit(avg_px_open=100.0, high=101.5, low=99.0), [True])

    def test_holds_between_take_profit_and_stop(self) -> None:
        self.assertEqual(self._exit(avg_px_open=100.0, high=101.4, low=95.0), [])

    def test_stop_below_deepest_safety_level(self) -> None:
        deepest = _safety_price(100.0, 10, base_dev=0.004, step_scale=1.19)
        self.assertEqual(self._exit(avg_px_open=100.0, high=100.0, low=deepest * 0.84), [True])

    def test_no_strategy_position_record_does_nothing(self) -> None:
        self.assertEqual(self._exit(avg_px_open=None, high=200.0, low=1.0), [])


if __name__ == "__main__":
    unittest.main()
