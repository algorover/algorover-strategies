import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bb_upper_cross_pct_trail_flip import (
    BbUpperCrossPctTrailFlip,
    BbUpperCrossPctTrailFlipConfig,
)


def _bar(close: float, ts: int, spread: float = 20.0) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + spread:.2f}"),
        low=Price.from_str(f"{close - spread:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = BbUpperCrossPctTrailFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )
        strategy = BbUpperCrossPctTrailFlip(config)
        self.assertEqual(strategy.config.bb_length, 20)
        self.assertEqual(strategy.config.bb_mult, 1.2)
        self.assertEqual(strategy.config.stop_loss_pct, 7.5)

    def test_advance_synthetic_bars(self) -> None:
        config = BbUpperCrossPctTrailFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )
        strategy = BbUpperCrossPctTrailFlip(config)
        price = 50000.0
        for i in range(30):
            price += 400.0 if i % 5 == 0 else -200.0
            strategy._advance(_bar(price, (i + 1) * 86_400_000_000_000), trade=False)
        self.assertGreaterEqual(len(strategy._closes), 20)
        self.assertIsNotNone(strategy._prev_upper)

    def _managed_strategy(self):
        strategy = BbUpperCrossPctTrailFlip(
            BbUpperCrossPctTrailFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
                initial_capital=100.0,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
            )
        )
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def test_managed_sizing_uses_exposure_and_emits_approval(self) -> None:
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bb_upper_cross_pct_trail_flip.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = strategy._qty(10.0)
        self.assertEqual(quantity.as_double(), 1.5)
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["event"], "order_sizing.approved")
        self.assertEqual(payload["context"]["target_notional"], 30.0)

    def test_exposure_and_precision_rejections_use_shared_codes(self) -> None:
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bb_upper_cross_pct_trail_flip.strategy.sizing_snapshot",
                return_value=(100.0, 80.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_sizing_exposure_limit_exceeded")

        strategy = self._managed_strategy()
        strategy.instrument.make_qty = lambda raw, round_down: (_ for _ in ()).throw(
            ValueError("precision rejected")
        )
        output = StringIO()
        with (
            patch(
                "strategies.bb_upper_cross_pct_trail_flip.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_quantity_invalid")

    def test_trail_uses_actual_average_fill_and_package_version(self) -> None:
        strategy = self._managed_strategy()
        stub = SimpleNamespace(
            config=strategy.config,
            cache=SimpleNamespace(
                positions_open=lambda **kwargs: [SimpleNamespace(avg_px_open=100.0)],
            ),
            id="test-strategy",
            _entry_price=1.0,
            _trail_peak=0.0,
            _trail_active=False,
            _side="flat",
        )
        BbUpperCrossPctTrailFlip._refresh_trail_from_position(stub, long=True)
        self.assertAlmostEqual(stub._entry_price, 100.0)
        self.assertAlmostEqual(stub._trail_peak, 100.0)
        self.assertEqual(stub._side, "long")
        resolved = resolve_strategy(
            "bb_upper_cross_pct_trail_flip",
            strategies_root=Path(__file__).parents[2],
        )
        self.assertEqual(resolved.strategy_cls, BbUpperCrossPctTrailFlip)


if __name__ == "__main__":
    unittest.main()
