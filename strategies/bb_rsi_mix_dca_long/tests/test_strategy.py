import json
import unittest
from datetime import datetime, timezone
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bb_rsi_mix_dca_long import BbRsiMixDcaLong, BbRsiMixDcaLongConfig

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(close: float, index: int) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 86_400_000_000_000
    px = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=BAR_TYPE,
        open=px,
        high=px,
        low=px,
        close=px,
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def _managed_strategy(
        self,
        *,
        leverage: float = 1.0,
        max_equivalent_leverage: float = 1.0,
    ) -> BbRsiMixDcaLong:
        return BbRsiMixDcaLong(
            BbRsiMixDcaLongConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                initial_capital=100_000.0,
                leverage=leverage,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=max_equivalent_leverage,
            ),
        )

    def _assert_rejection(self, strategy, *, code: str) -> None:
        strategy.instrument = SimpleNamespace(
            multiplier=1.0,
            make_qty=lambda raw, round_down=True: Quantity.from_int(max(1, int(raw))),
            min_quantity=None,
            min_notional=None,
        )
        with patch(
            "strategies.bb_rsi_mix_dca_long.strategy.sizing_snapshot",
            return_value=(100_000.0, 100_000.0, 0.0),
        ), patch(
            "strategies.bb_rsi_mix_dca_long.strategy.emit_order_sizing_rejection",
        ) as emit:
            self.assertIsNone(strategy._qty(100.0, scale=1.0))
        self.assertEqual(emit.call_args.kwargs["error"].code.value, code)

    def test_config_constructs(self):
        config = BbRsiMixDcaLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=100_000.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )
        self.assertEqual(BbRsiMixDcaLong(config).config.max_legs, 5)

    def test_advance_smoke(self):
        strategy = BbRsiMixDcaLong(
            BbRsiMixDcaLongConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                initial_capital=100_000.0,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
            ),
        )
        for i in range(45):
            strategy._advance(_bar(100.0 + i * 0.3, i), trade=False)
        result = strategy._advance(_bar(113.5, 45), trade=True)
        self.assertIsNotNone(result)

    def test_existing_position_or_reserved_order_blocks_dca_add(self):
        self._assert_rejection(
            self._managed_strategy(),
            code="ORDER_SIZING_EXPOSURE_LIMIT_EXCEEDED",
        )

    def test_leverage_and_dca_scale_use_shared_approval(self):
        strategy = self._managed_strategy(leverage=2.0, max_equivalent_leverage=2.0)
        strategy.instrument = SimpleNamespace(
            multiplier=10.0,
            make_qty=lambda raw, round_down=True: Quantity.from_int(max(1, int(raw))),
            min_quantity=None,
            min_notional=None,
        )
        with patch(
            "strategies.bb_rsi_mix_dca_long.strategy.sizing_snapshot",
            return_value=(100_000.0, 0.0, 0.0),
        ), patch(
            "strategies.bb_rsi_mix_dca_long.strategy.emit_order_sizing_approved",
        ) as emit:
            quantity = strategy._qty(100.0, scale=1.5)
        self.assertIsNotNone(quantity)
        self.assertGreater(quantity.as_double(), 0.0)
        self.assertEqual(emit.call_args.kwargs["context"]["dca_scale"], 1.5)

    def test_rounding_and_minimum_errors_keep_shared_codes(self):
        strategy = self._managed_strategy()
        strategy.instrument = SimpleNamespace(
            multiplier=1.0,
            make_qty=lambda raw, round_down=True: Quantity.from_int(0),
            min_quantity=None,
            min_notional=None,
        )
        with patch(
            "strategies.bb_rsi_mix_dca_long.strategy.sizing_snapshot",
            return_value=(100_000.0, 0.0, 0.0),
        ), patch(
            "strategies.bb_rsi_mix_dca_long.strategy.emit_order_sizing_rejection",
        ) as emit:
            self.assertIsNone(strategy._qty(100.0, scale=1.0))
        self.assertEqual(emit.call_args.kwargs["error"].code.value, "ORDER_SIZE_BELOW_MINIMUM")


if __name__ == "__main__":
    unittest.main()
