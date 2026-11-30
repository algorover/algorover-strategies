import io
import json
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.adaptive_ma_rsi_bb_flip import AdaptiveMaRsiBbFlip, AdaptiveMaRsiBbFlipConfig


def _bar(close: float, i: int) -> Bar:
    bt = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    px = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=bt,
        open=px,
        high=Price.from_str(f"{close + 50:.2f}"),
        low=Price.from_str(f"{close - 50:.2f}"),
        close=px,
        volume=Quantity.from_str("10"),
        ts_event=i,
        ts_init=i,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = AdaptiveMaRsiBbFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100_000,
            order_fraction=0.30,
        )
        self.assertEqual(config.fast_ma_length, 10)
        self.assertAlmostEqual(config.order_fraction, 0.30)
        self.assertEqual(config.stop_loss_pct, 8.0)
        self.assertEqual(config.max_hold_bars, 30)

    def test_advance_path(self):
        strategy = AdaptiveMaRsiBbFlip(
            AdaptiveMaRsiBbFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
                initial_capital=100_000,
                order_fraction=0.30,
                fast_ma_length=5,
                slow_ma_length=10,
                rsi_length=5,
                bb_length=10,
                warmup_days=30,
            )
        )
        for i in range(30):
            close = 50000.0 + (i % 5) * 80.0
            result = strategy._advance(_bar(close, i), trade=False)
            if i < 14:
                self.assertIsNone(result)
        for i in range(30, 45):
            close = 50000.0 + i * 60.0
            result = strategy._advance(_bar(close, i), trade=True)
            if result is not None:
                self.assertEqual(len(result), 2)

    def test_managed_sizing_emits_approved_event_and_scales_with_leverage(self) -> None:
        config = AdaptiveMaRsiBbFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=1_000,
            leverage=2.0,
            order_fraction=0.25,
        )
        strategy = AdaptiveMaRsiBbFlip(config)
        strategy.instrument = SimpleNamespace(
            multiplier=1.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: SimpleNamespace(as_double=lambda: raw),
        )
        output = io.StringIO()
        with redirect_stdout(output):
            quantity = strategy._qty(100.0)

        self.assertEqual(quantity.as_double(), 5.0)
        payload = json.loads(output.getvalue().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["event"], "order_sizing.approved")
        self.assertEqual(payload["context"]["target_notional"], 500.0)
        self.assertEqual(payload["context"]["leverage"], 2.0)

    def test_rounding_failure_preserves_order_quantity_invalid_event(self) -> None:
        config = AdaptiveMaRsiBbFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=1_000,
            order_fraction=0.25,
        )
        strategy = AdaptiveMaRsiBbFlip(config)

        def reject_rounding(raw, round_down):
            raise ValueError("secret-looking arbitrary instrument error")

        strategy.instrument = SimpleNamespace(
            multiplier=1.0,
            min_quantity=None,
            min_notional=None,
            make_qty=reject_rounding,
        )
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertIsNone(strategy._qty(100.0))

        payload = json.loads(output.getvalue().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_quantity_invalid")
        self.assertEqual(payload["error"]["effect"], "known_no_effect")
        self.assertFalse(payload["error"]["retry_safe"])
        self.assertEqual(payload["error"]["recovery"], "correct_input")
        self.assertNotIn("secret-looking", output.getvalue())

    def test_exposure_limit_emits_order_sizing_exposure_limit_exceeded(self) -> None:
        config = AdaptiveMaRsiBbFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=1_000,
            leverage=1.0,
            order_fraction=0.5,
            max_total_exposure_fraction=1.0, max_equivalent_leverage=0.1,
        )
        strategy = AdaptiveMaRsiBbFlip(config)
        strategy.instrument = SimpleNamespace(
            multiplier=1.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: SimpleNamespace(as_double=lambda: raw),
        )
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertIsNone(strategy._qty(100.0))
        payload = json.loads(output.getvalue().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_sizing_exposure_limit_exceeded")
        self.assertEqual(payload["error"]["effect"], "known_no_effect")
        self.assertFalse(payload["error"]["retry_safe"])
        self.assertEqual(payload["error"]["recovery"], "correct_input")

    def test_long_stop_hits_close_reduce_only_position(self) -> None:
        strategy = AdaptiveMaRsiBbFlip(
            AdaptiveMaRsiBbFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
                initial_capital=100_000,
                order_fraction=0.30,
                stop_loss_pct=5.0,
                max_hold_bars=100,
            ),
        )
        strategy.instrument = object()
        strategy._has_pending = lambda: False
        strategy._advance = lambda bar, trade=True: (False, False)
        strategy._entry_price = 100.0
        strategy._hold_bars = 1
        closed: list[tuple[object, dict[str, object]]] = []
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append((instrument_id, kwargs))
        portfolio = SimpleNamespace(
            is_net_long=lambda _instrument_id: True,
            is_net_short=lambda _instrument_id: False,
        )
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio:
            mocked_portfolio.return_value = portfolio
            strategy.on_bar(_bar(94.0, 0))
        self.assertEqual(closed, [(strategy.config.instrument_id, {"reduce_only": True})])
        self.assertEqual(strategy._entry_price, 0.0)

    def test_max_hold_bars_closes_reduce_only_position(self) -> None:
        strategy = AdaptiveMaRsiBbFlip(
            AdaptiveMaRsiBbFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
                initial_capital=100_000,
                order_fraction=0.30,
                stop_loss_pct=50.0,
                max_hold_bars=3,
            ),
        )
        strategy.instrument = object()
        strategy._has_pending = lambda: False
        strategy._advance = lambda bar, trade=True: (False, False)
        strategy._entry_price = 100.0
        strategy._hold_bars = 2
        closed: list[tuple[object, dict[str, object]]] = []
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append((instrument_id, kwargs))
        portfolio = SimpleNamespace(
            is_net_long=lambda _instrument_id: True,
            is_net_short=lambda _instrument_id: False,
        )
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio:
            mocked_portfolio.return_value = portfolio
            strategy.on_bar(_bar(100.0, 0))
        self.assertEqual(closed, [(strategy.config.instrument_id, {"reduce_only": True})])
        self.assertEqual(strategy._hold_bars, 0)


if __name__ == "__main__":
    unittest.main()
