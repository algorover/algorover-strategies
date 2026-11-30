import unittest
import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bluewave_mfi_squeeze_bracket_flip import (
    BluewaveMfiSqueezeBracketFlip,
    BluewaveMfiSqueezeBracketFlipConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = BluewaveMfiSqueezeBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=0.3,
            max_equivalent_leverage=1.0,
        )
        strategy = BluewaveMfiSqueezeBracketFlip(config)
        self.assertEqual(strategy.config.mfi_length, 58)

    def test_advance_numeric_path(self) -> None:
        config = BluewaveMfiSqueezeBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            bluewave_length=5,
            mfi_length=5,
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=0.3,
            max_equivalent_leverage=1.0,
        )
        strategy = BluewaveMfiSqueezeBracketFlip(config)
        close = 100.0
        for index in range(25):
            close += 0.3 if index % 3 else -0.1
            bar = Bar(
                bar_type=config.bar_type,
                open=Price.from_str(f"{close - 0.2:.2f}"),
                high=Price.from_str(f"{close + 0.5:.2f}"),
                low=Price.from_str(f"{close - 0.5:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("10"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            strategy._advance(bar, trade=False)

    def _managed_strategy(self) -> BluewaveMfiSqueezeBracketFlip:
        strategy = BluewaveMfiSqueezeBracketFlip(
            BluewaveMfiSqueezeBracketFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
                initial_capital=100.0,
                leverage=2.0,
                order_fraction=0.3,
                max_total_exposure_fraction=0.6,
                max_equivalent_leverage=2.0,
            ),
        )
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def test_managed_sizing_and_existing_exposure_rejection(self) -> None:
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bluewave_mfi_squeeze_bracket_flip.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = strategy._qty(10.0)
        self.assertEqual(quantity.as_double(), 3.0)
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["event"], "order_sizing.approved")
        self.assertEqual(payload["context"]["target_notional"], 60.0)

        for snapshot in ((100.0, 200.0, 0.0), (100.0, 0.0, 200.0)):
            output = StringIO()
            with (
                patch(
                    "strategies.bluewave_mfi_squeeze_bracket_flip.strategy.sizing_snapshot",
                    return_value=snapshot,
                ),
                redirect_stdout(output),
            ):
                self.assertIsNone(strategy._qty(10.0))
            payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
            self.assertEqual(payload["error"]["code"], "order_sizing_exposure_limit_exceeded")

    def test_manifest_declares_public_cap_and_private_envelope(self) -> None:
        package_root = Path(__file__).resolve().parents[1]
        manifest = json.loads((package_root / "marketplace.json").read_text())
        definitions = {item["name"]: item for item in manifest["parameter_definitions"]}
        self.assertEqual(definitions["max_equivalent_leverage"]["role"], "public_runtime")
        self.assertTrue(definitions["max_equivalent_leverage"]["editable"])
        self.assertEqual(definitions["max_total_exposure_fraction"]["role"], "strategy_private")
        self.assertFalse(definitions["max_total_exposure_fraction"]["editable"])


if __name__ == "__main__":
    unittest.main()
