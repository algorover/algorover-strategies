import unittest
from datetime import datetime, timezone
import json
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bitlinc_marsi_band_bracket import BitlincMarsiBandBracket, BitlincMarsiBandBracketConfig

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")


def _make_bar(close: float, *, index: int) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 7_200_000_000_000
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
    def test_config_constructs(self):
        config = BitlincMarsiBandBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.3,
        )
        strategy = BitlincMarsiBandBracket(config)
        self.assertEqual(strategy.config.rsi_length, 31)

    def test_advance_warmup_path(self):
        config = BitlincMarsiBandBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            ma_length=5,
            rsi_length=3,
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.3,
        )
        strategy = BitlincMarsiBandBracket(config)
        closes = [100.0 + i * 0.3 for i in range(120)]
        for index, close in enumerate(closes, start=1):
            strategy._advance(bar=_make_bar(close, index=index), trade=False)
        result = strategy._advance(bar=_make_bar(closes[-1], index=len(closes) + 1), trade=True)
        self.assertIsNotNone(result)

    def _managed_strategy(self):
        strategy = BitlincMarsiBandBracket(BitlincMarsiBandBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=100.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=0.3,
            max_equivalent_leverage=1.0,
        ))
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def test_managed_sizing_rejects_filled_and_reserved_exposure(self):
        strategy = self._managed_strategy()
        output = StringIO()
        with patch(
            "strategies.bitlinc_marsi_band_bracket.strategy.sizing_snapshot",
            return_value=(100.0, 0.0, 0.0),
        ), redirect_stdout(output):
            quantity = strategy._qty(10.0)
        self.assertEqual(quantity.as_double(), 1.5)
        for gross, reserved in ((100.0, 0.0), (0.0, 100.0)):
            output = StringIO()
            with patch(
                "strategies.bitlinc_marsi_band_bracket.strategy.sizing_snapshot",
                return_value=(100.0, gross, reserved),
            ), redirect_stdout(output):
                self.assertIsNone(strategy._qty(10.0))
            self.assertIn('"event":"order_sizing.rejected"', output.getvalue())

    def test_opposite_signal_closes_and_waits_for_flat(self):
        strategy = self._managed_strategy()
        with (
            patch.object(strategy, "close_all_positions") as close,
            patch.object(strategy, "_enter") as enter,
        ):
            strategy._close_for_reversal(OrderSide.BUY)
        close.assert_called_once_with(strategy.config.instrument_id, reduce_only=True)
        enter.assert_not_called()
        self.assertEqual(strategy._pending_side, OrderSide.BUY)

        not_flat = SimpleNamespace(is_flat=lambda _instrument: False)
        with (
            patch.object(BitlincMarsiBandBracket, "portfolio", new_callable=PropertyMock, return_value=not_flat),
            patch.object(strategy, "_enter") as enter,
        ):
            self.assertFalse(strategy._process_pending_side(100.0))
        enter.assert_not_called()

        flat = SimpleNamespace(is_flat=lambda _instrument: True)
        with (
            patch.object(BitlincMarsiBandBracket, "portfolio", new_callable=PropertyMock, return_value=flat),
            patch.object(strategy, "_enter") as enter,
            patch.object(strategy, "_set_bracket") as bracket,
        ):
            self.assertTrue(strategy._process_pending_side(100.0))
        enter.assert_called_once_with(OrderSide.BUY, 100.0)
        bracket.assert_called_once_with(100.0, OrderSide.BUY)


if __name__ == "__main__":
    unittest.main()
