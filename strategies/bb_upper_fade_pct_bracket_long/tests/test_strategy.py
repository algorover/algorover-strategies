import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bb_upper_fade_pct_bracket_long import (
    BbUpperFadePctBracketLong,
    BbUpperFadePctBracketLongConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar(close: float, index: int) -> Bar:
    ts = index * 3_600_000_000_000
    price = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=BAR_TYPE,
        open=price,
        high=Price.from_str(f"{close + 1:.2f}"),
        low=Price.from_str(f"{close - 1:.2f}"),
        close=price,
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
        return BbUpperFadePctBracketLongConfig(**values)

    def test_config_constructs(self):
        config = self._config()
        strategy = BbUpperFadePctBracketLong(config)
        self.assertEqual(strategy.config.bb_length, 25)
        self.assertFalse(strategy.config.invert_buy_logic)
        self.assertEqual(strategy.config.cooldown_hours, 6)

    def test_advance_synthetic_bars(self):
        config = self._config()
        strategy = BbUpperFadePctBracketLong(config)
        last = None
        for i in range(40):
            last = strategy._advance(_bar(100.0 + (i % 11) * 0.4, i), trade=False)
        self.assertIsNotNone(last)
        self.assertEqual(len(last), 2)
        result = strategy._advance(_bar(101.0, 40), trade=True)
        self.assertEqual(len(result), 2)

    def _managed_strategy(self):
        strategy = BbUpperFadePctBracketLong(self._config())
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
                "strategies.bb_upper_fade_pct_bracket_long.strategy.sizing_snapshot",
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
                "strategies.bb_upper_fade_pct_bracket_long.strategy.sizing_snapshot",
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
                "strategies.bb_upper_fade_pct_bracket_long.strategy.sizing_snapshot",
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

    def test_bracket_uses_actual_fill_price(self):
        strategy = self._managed_strategy()
        strategy._entry_price = 110.0
        cache = SimpleNamespace(
            positions_open=lambda **kwargs: [SimpleNamespace(avg_px_open=100.0)],
        )
        with patch.object(type(strategy), "cache", new_callable=PropertyMock, return_value=cache):
            self.assertTrue(strategy._bracket_hit(high=101.0, low=98.0, close=101.0))
        self.assertEqual(strategy._entry_price, 100.0)

    def test_shutdown_flattens_reduce_only(self):
        strategy = self._managed_strategy()
        cancelled = []
        closed = []
        strategy.cancel_all_orders = lambda instrument_id: cancelled.append(instrument_id)
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append(
            (instrument_id, kwargs),
        )
        strategy.unsubscribe_bars = lambda bar_type: None
        strategy.on_stop()
        self.assertEqual(cancelled, [strategy.config.instrument_id])
        self.assertEqual(
            closed,
            [(strategy.config.instrument_id, {"reduce_only": True})],
        )


if __name__ == "__main__":
    unittest.main()
