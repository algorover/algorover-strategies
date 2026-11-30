import json
import unittest
from datetime import datetime
from datetime import timezone
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price
from nautilus_trader.model.objects import Quantity

from strategies.bb_wma_atr_momentum_flip import BbWmaAtrMomentumFlip, BbWmaAtrMomentumFlipConfig

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _make_bar(*, index: int, close: float) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 3_600_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 1:.2f}"),
        low=Price.from_str(f"{close - 1:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def _config(self, **overrides):
        values = {
            "instrument_id": InstrumentId.from_str("HYPEUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            "initial_capital": 100.0,
            "leverage": 1.0,
            "order_fraction": 0.3,
            "max_total_exposure_fraction": 1.0,
            "max_equivalent_leverage": 1.0,
        }
        values.update(overrides)
        return BbWmaAtrMomentumFlipConfig(**values)

    def test_config_constructs(self):
        config = self._config()
        strategy = BbWmaAtrMomentumFlip(config)
        self.assertEqual(strategy.config.ma_length, 99)

    def test_advance_warmup_path(self):
        config = self._config(
            ma_length=10,
            bb_length=5,
            atr_length=5,
        )
        strategy = BbWmaAtrMomentumFlip(config)
        for index in range(1, 15):
            strategy._advance(_make_bar(index=index, close=100.0 + index), trade=False)
        result = strategy._advance(_make_bar(index=15, close=120.0), trade=True)
        self.assertIsNotNone(result)
        self.assertIn("long_entry", result)

    def _managed_strategy(self):
        strategy = BbWmaAtrMomentumFlip(self._config())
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
                "strategies.bb_wma_atr_momentum_flip.strategy.sizing_snapshot",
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
                "strategies.bb_wma_atr_momentum_flip.strategy.sizing_snapshot",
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
                "strategies.bb_wma_atr_momentum_flip.strategy.sizing_snapshot",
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

    def test_stop_refreshes_from_actual_fill(self):
        strategy = self._managed_strategy()
        strategy._stop_distance = 10.0
        cache = SimpleNamespace(
            positions_open=lambda **kwargs: [SimpleNamespace(avg_px_open=100.0)],
        )
        with patch.object(type(strategy), "cache", new_callable=PropertyMock, return_value=cache):
            strategy._refresh_stop_from_position(is_long=False, is_short=True)
        self.assertEqual(strategy._vol_stop, 110.0)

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
