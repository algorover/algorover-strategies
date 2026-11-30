import json
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bb_stoch_atr_rr_bracket_flip import (
    BbStochAtrRrBracketFlip,
    BbStochAtrRrBracketFlipConfig,
)

BAR_TYPE = BarType.from_str("HYPEUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL")
WARMUP_DAYS = 30
BARS_PER_DAY = 96
BAR_COUNT = min(3000, WARMUP_DAYS * BARS_PER_DAY)


def _make_bar(close: float, *, index: int) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 900_000_000_000
    spread = max(close * 0.002, 1.0)
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close - spread * 0.2:.2f}"),
        high=Price.from_str(f"{close + spread:.2f}"),
        low=Price.from_str(f"{close - spread:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def _config(self, **overrides):
        values = {
            "instrument_id": InstrumentId.from_str("HYPEUSDT-PERP.BINANCE"),
            "bar_type": BAR_TYPE,
            "initial_capital": 100.0,
            "leverage": 1.0,
            "order_fraction": 0.3,
            "max_total_exposure_fraction": 1.0,
            "max_equivalent_leverage": 1.0,
        }
        values.update(overrides)
        return BbStochAtrRrBracketFlipConfig(**values)

    def test_config_constructs(self) -> None:
        config = self._config()
        strategy = BbStochAtrRrBracketFlip(config)
        self.assertEqual(strategy.config.bb_length, 20)

    def test_advance_numeric_path(self) -> None:
        strategy = BbStochAtrRrBracketFlip(
            self._config(bb_length=5, stoch_length=5, atr_length=5)
        )
        price = 50000.0
        for index in range(BAR_COUNT):
            price += (index % 7 - 3) * 5.0
            long_sig, short_sig = strategy._advance(_make_bar(price, index=index), trade=False)
            self.assertIsInstance(long_sig, bool)
            self.assertIsInstance(short_sig, bool)
        self.assertTrue(strategy._atr.initialized)

    def _managed_strategy(self):
        strategy = BbStochAtrRrBracketFlip(self._config())
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def test_exposure_snapshot_rejects_existing_position(self):
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bb_stoch_atr_rr_bracket_flip.strategy.sizing_snapshot",
                return_value=(100.0, 80.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(1.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["event"], "order_sizing.rejected")
        self.assertEqual(payload["error"]["code"], "order_sizing_exposure_limit_exceeded")

    def test_exposure_snapshot_rejects_reserved_opening_order(self):
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bb_stoch_atr_rr_bracket_flip.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 80.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(1.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_sizing_exposure_limit_exceeded")

    def test_managed_sizing_uses_contract_multiplier_and_emits_approval(self):
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bb_stoch_atr_rr_bracket_flip.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = strategy._qty(10.0)
        self.assertEqual(quantity.as_double(), 1.5)
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["event"], "order_sizing.approved")
        self.assertEqual(payload["context"]["target_notional"], 30.0)
        self.assertEqual(payload["context"]["actual_notional"], 30.0)

    def test_atr_bracket_state_remains_entry_relative(self):
        strategy = self._managed_strategy()
        strategy._atr.value = 2.0
        strategy._set_brackets(100.0, long=True)
        self.assertEqual(strategy._stop_price, 98.0)
        self.assertEqual(strategy._take_profit_price, 106.0)


if __name__ == "__main__":
    unittest.main()
