import json
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bear_macd_ema450_short_bracket import BearMacdEma450ShortBracket, BearMacdEma450ShortBracketConfig

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")


def _bar(close: float, index: int, high: float | None = None, low: float | None = None) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 7_200_000_000_000
    hi = high if high is not None else close + 50.0
    lo = low if low is not None else close - 50.0
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close - 10:.2f}"),
        high=Price.from_str(f"{hi:.2f}"),
        low=Price.from_str(f"{lo:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class BearMacdEma450ShortBracketTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = BearMacdEma450ShortBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=100000.0,
            order_fraction=0.3,
        )
        strategy = BearMacdEma450ShortBracket(config)
        self.assertEqual(strategy.config.slow_ema_length, 450)

    def test_advance_warmup_path(self) -> None:
        config = BearMacdEma450ShortBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=100000.0,
            order_fraction=0.3,
            slow_ema_length=20,
            macd_fast=5,
            macd_slow=10,
            macd_signal=3,
        )
        strategy = BearMacdEma450ShortBracket(config)
        price = 50000.0
        for index in range(1, 50):
            wobble = (index % 5) * 20.0
            strategy._advance(_bar(price + wobble, index), trade=False)
        result = strategy._advance(_bar(price, 50), trade=True)
        self.assertIsInstance(result, bool)

    def test_default_json_bar_type(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        config = json.loads((package_dir / "configs" / "default.json").read_text(encoding="utf-8"))
        self.assertIn("2-HOUR", config["strategy"]["bar_type"])

    def _managed_strategy(self):
        strategy = BearMacdEma450ShortBracket(
            BearMacdEma450ShortBracketConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                initial_capital=100.0,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=0.3,
                max_equivalent_leverage=1.0,
            ),
        )
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def test_existing_or_reserved_exposure_rejects_opening(self):
        for gross, reserved in ((100.0, 0.0), (0.0, 100.0)):
            output = StringIO()
            with (
                patch(
                    "strategies.bear_macd_ema450_short_bracket.strategy.sizing_snapshot",
                    return_value=(100.0, gross, reserved),
                ),
                redirect_stdout(output),
            ):
                self.assertIsNone(self._managed_strategy()._qty(10.0))
            line = output.getvalue().strip()
            payload = json.loads(line.removeprefix("EDGE_EVENT "))
            self.assertEqual(payload["event"], "order_sizing.rejected")
            self.assertEqual(payload["error"]["code"], "order_sizing_exposure_limit_exceeded")
            self.assertEqual(payload["error"]["effect"], "known_no_effect")
            self.assertFalse(payload["error"]["retry_safe"])
            self.assertEqual(payload["error"]["recovery"], "correct_input")

    def test_flat_entry_quantity_uses_contract_multiplier(self):
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bear_macd_ema450_short_bracket.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = strategy._qty(10.0)
        self.assertEqual(quantity.as_double(), 1.5)
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["event"], "order_sizing.approved")
        self.assertEqual(payload["context"]["actual_notional"], 30.0)


if __name__ == "__main__":
    unittest.main()
