import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bb_rsi_macd_stoch_event_flip import (
    BbRsiMacdStochEventFlip,
    BbRsiMacdStochEventFlipConfig,
)


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 2:.2f}"),
        low=Price.from_str(f"{close - 2:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def _managed_strategy(
        self,
        *,
        leverage: float = 1.0,
        max_equivalent_leverage: float = 1.0,
    ) -> BbRsiMacdStochEventFlip:
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        return BbRsiMacdStochEventFlip(
            BbRsiMacdStochEventFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=bar_type,
                initial_capital=100_000.0,
                leverage=leverage,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=max_equivalent_leverage,
            ),
        )

    def _assert_rejection(self, strategy, *, code: str) -> None:
        instrument = SimpleNamespace(
            multiplier=1.0,
            make_qty=lambda raw, round_down=True: Quantity.from_int(max(1, int(raw))),
            min_quantity=None,
            min_notional=None,
        )
        strategy.instrument = instrument
        with patch(
            "strategies.bb_rsi_macd_stoch_event_flip.strategy.sizing_snapshot",
            return_value=(100_000.0, 100_000.0, 0.0),
        ), patch(
            "strategies.bb_rsi_macd_stoch_event_flip.strategy.emit_order_sizing_rejection",
        ) as emit:
            self.assertIsNone(strategy._qty(100.0))
        self.assertEqual(emit.call_args.kwargs["error"].code.value, code)

    def test_config_constructs(self):
        config = BbRsiMacdStochEventFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100_000.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )
        strategy = BbRsiMacdStochEventFlip(config)
        self.assertEqual(strategy.config.bb_length, 20)

    def test_advance_synthetic_bars(self):
        config = BbRsiMacdStochEventFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100_000.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )
        strategy = BbRsiMacdStochEventFlip(config)
        for i in range(40):
            strategy._advance(_bar(50000.0 + i * 100.0, i * 86_400_000_000_000), trade=False)

    def test_existing_position_or_reserved_order_blocks_opening(self):
        strategy = self._managed_strategy()
        self._assert_rejection(strategy, code="ORDER_SIZING_EXPOSURE_LIMIT_EXCEEDED")

    def test_leverage_uses_contract_multiplier_and_emits_approval(self):
        strategy = self._managed_strategy(leverage=2.0, max_equivalent_leverage=2.0)
        strategy.instrument = SimpleNamespace(
            multiplier=10.0,
            make_qty=lambda raw, round_down=True: Quantity.from_int(max(1, int(raw))),
            min_quantity=None,
            min_notional=None,
        )
        with patch(
            "strategies.bb_rsi_macd_stoch_event_flip.strategy.sizing_snapshot",
            return_value=(100_000.0, 0.0, 0.0),
        ), patch(
            "strategies.bb_rsi_macd_stoch_event_flip.strategy.emit_order_sizing_approved",
        ) as emit:
            quantity = strategy._qty(100.0)
        self.assertIsNotNone(quantity)
        self.assertGreater(quantity.as_double(), 0.0)
        self.assertEqual(emit.call_args.kwargs["context"]["quantity"], quantity.as_double())

    def test_rounding_and_minimum_errors_keep_shared_codes(self):
        strategy = self._managed_strategy()
        strategy.instrument = SimpleNamespace(
            multiplier=1.0,
            make_qty=lambda raw, round_down=True: Quantity.from_int(0),
            min_quantity=None,
            min_notional=None,
        )
        with patch(
            "strategies.bb_rsi_macd_stoch_event_flip.strategy.sizing_snapshot",
            return_value=(100_000.0, 0.0, 0.0),
        ), patch(
            "strategies.bb_rsi_macd_stoch_event_flip.strategy.emit_order_sizing_rejection",
        ) as emit:
            self.assertIsNone(strategy._qty(100.0))
        self.assertIn(
            emit.call_args.kwargs["error"].code.value,
            {"ORDER_QUANTITY_INVALID", "ORDER_SIZE_BELOW_MINIMUM"},
        )


if __name__ == "__main__":
    unittest.main()
