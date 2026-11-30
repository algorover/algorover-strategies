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

from strategies.bb_wma_band_trail_bracket_flip import (
    BbWmaBandTrailBracketFlip,
    BbWmaBandTrailBracketFlipConfig,
)


BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")


def _bar(close: float, ts: int) -> Bar:
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close - 5:.2f}"),
        high=Price.from_str(f"{close + 20:.2f}"),
        low=Price.from_str(f"{close - 20:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def _config(self, **overrides):
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BAR_TYPE,
            "initial_capital": 100.0,
            "leverage": 1.0,
            "order_fraction": 0.3,
            "max_total_exposure_fraction": 1.0,
            "max_equivalent_leverage": 1.0,
        }
        values.update(overrides)
        return BbWmaBandTrailBracketFlipConfig(**values)

    def test_config_constructs(self) -> None:
        strategy = BbWmaBandTrailBracketFlip(self._config())
        self.assertTrue(strategy.config.reversal_entry)

    def test_advance_numeric_path(self) -> None:
        strategy = BbWmaBandTrailBracketFlip(self._config(bb_length=5))
        for index in range(25):
            strategy._advance(_bar(50000.0 + index * 10.0, index + 1), trade=False)
        self.assertTrue(strategy._wma.initialized)

    def _managed_strategy(self):
        strategy = BbWmaBandTrailBracketFlip(self._config())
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
                "strategies.bb_wma_band_trail_bracket_flip.strategy.sizing_snapshot",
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
                "strategies.bb_wma_band_trail_bracket_flip.strategy.sizing_snapshot",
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
                "strategies.bb_wma_band_trail_bracket_flip.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_quantity_invalid")

    def test_brackets_use_actual_average_fill_and_close_reduce_only(self) -> None:
        strategy = self._managed_strategy()
        cache = SimpleNamespace(
            positions_open=lambda **kwargs: [SimpleNamespace(avg_px_open=100.0)],
        )
        with patch.object(type(strategy), "cache", new_callable=PropertyMock, return_value=cache):
            strategy._refresh_bracket_from_position(long=True)
        self.assertAlmostEqual(strategy._entry_price, 100.0)
        self.assertAlmostEqual(strategy._trail_stop, 98.0)
        self.assertAlmostEqual(strategy._take_profit, 104.0)
        with patch.object(strategy, "close_all_positions") as close:
            self.assertTrue(strategy._manage_bracket(high=100.0, low=97.0, long=True))
        close.assert_called_once_with(strategy.config.instrument_id, reduce_only=True)

    def test_manifest_is_v2_and_versioned(self) -> None:
        manifest = json.loads((Path(__file__).parents[1] / "marketplace.json").read_text())
        self.assertIn("v2_admission", manifest)
        self.assertNotIn("v3_admission", manifest)


if __name__ == "__main__":
    unittest.main()
