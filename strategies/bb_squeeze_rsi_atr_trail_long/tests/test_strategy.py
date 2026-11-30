import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bb_squeeze_rsi_atr_trail_long import (
    BbSqueezeRsiAtrTrailLong,
    BbSqueezeRsiAtrTrailLongConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = BbSqueezeRsiAtrTrailLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )
        strategy = BbSqueezeRsiAtrTrailLong(config)
        self.assertEqual(strategy.config.bb_length, 20)

    def test_advance_numeric_path(self) -> None:
        config = BbSqueezeRsiAtrTrailLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            bb_length=5,
            rsi_fast_length=5,
            rsi_slow_length=5,
            initial_capital=100.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )
        strategy = BbSqueezeRsiAtrTrailLong(config)
        bar_type = config.bar_type
        close = 150.0
        for index in range(25):
            close += 0.3
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 0.1:.4f}"),
                high=Price.from_str(f"{close + 0.5:.4f}"),
                low=Price.from_str(f"{close - 0.5:.4f}"),
                close=Price.from_str(f"{close:.4f}"),
                volume=Quantity.from_str("50"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            result = strategy._advance(bar, trade=False)
            if index >= 15:
                self.assertIsNotNone(result)

    def _managed_strategy(self) -> BbSqueezeRsiAtrTrailLong:
        strategy = BbSqueezeRsiAtrTrailLong(
            BbSqueezeRsiAtrTrailLongConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
                initial_capital=100.0,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
            ),
        )
        strategy.instrument = SimpleNamespace(
            id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def test_managed_sizing_counts_current_and_reserved_exposure(self) -> None:
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bb_squeeze_rsi_atr_trail_long.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            patch.object(type(strategy), "order_factory", new_callable=PropertyMock) as factory,
            redirect_stdout(output),
        ):
            factory.return_value = SimpleNamespace(market=lambda **kwargs: kwargs)
            strategy.submit_order = lambda order: None
            self.assertTrue(strategy._enter(10.0, 5.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["event"], "order_sizing.approved")
        self.assertEqual(payload["context"]["current_equity"], 100.0)
        self.assertEqual(strategy._entry_price, 10.0)
        self.assertEqual(strategy._stop_price, 5.0)

        output = StringIO()
        with (
            patch(
                "strategies.bb_squeeze_rsi_atr_trail_long.strategy.sizing_snapshot",
                return_value=(100.0, 60.0, 20.0),
            ),
            redirect_stdout(output),
        ):
            self.assertFalse(strategy._enter(10.0, 5.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_sizing_exposure_limit_exceeded")

    def test_precision_rejection_uses_order_quantity_invalid(self) -> None:
        strategy = self._managed_strategy()
        strategy.instrument.make_qty = lambda raw, round_down: (_ for _ in ()).throw(
            ValueError("precision rejected"),
        )
        output = StringIO()
        with (
            patch(
                "strategies.bb_squeeze_rsi_atr_trail_long.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertFalse(strategy._enter(10.0, 5.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_quantity_invalid")

    def test_manifest_has_single_v2_admission(self) -> None:
        manifest = json.loads((Path(__file__).parents[1] / "marketplace.json").read_text())
        self.assertIn("v2_admission", manifest)
        self.assertNotIn("v3_admission", manifest)


if __name__ == "__main__":
    unittest.main()
