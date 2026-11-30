import io
import json
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.adaptive_ma_matrix_atr_bracket_flip import (
    AdaptiveMaMatrixAtrBracketFlip,
    AdaptiveMaMatrixAtrBracketFlipConfig,
)


def _bar(bar_type: BarType, open_: float, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("500.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = AdaptiveMaMatrixAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            initial_capital=100_000,
            order_fraction=0.30,
            fast_ma_length=5,
            slow_ma_length=8,
            atr_period=5,
            volume_avg_period=5,
            use_trend_filter=False,
        )
        self.strategy = AdaptiveMaMatrixAtrBracketFlip(self.config)

    def test_htf_trend_update(self) -> None:
        for idx in range(12):
            self.strategy._advance_htf(100.0 + idx * 2.0)
        self.assertTrue(self.strategy._htf_ready)

    def test_advance_numeric_path(self) -> None:
        close = 70000.0
        for index in range(40):
            close += 50.0 if index % 2 else -20.0
            bar = _bar(
                self.bar_type,
                open_=close - 10.0,
                high=close + 80.0,
                low=close - 80.0,
                close=close,
                ts=(index + 1) * 3_600_000_000_000,
            )
            result = self.strategy._advance(bar, trade=False)
        self.assertIsNone(result)

    def test_managed_sizing_emits_approved_event_and_scales_with_leverage(self) -> None:
        config = AdaptiveMaMatrixAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            initial_capital=1_000,
            leverage=2.0,
            order_fraction=0.25,
        )
        strategy = AdaptiveMaMatrixAtrBracketFlip(config)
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
        config = AdaptiveMaMatrixAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            initial_capital=1_000,
            order_fraction=0.25,
        )
        strategy = AdaptiveMaMatrixAtrBracketFlip(config)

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
        config = AdaptiveMaMatrixAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            initial_capital=1_000,
            leverage=1.0,
            order_fraction=0.5,
            max_total_exposure_fraction=1.0, max_equivalent_leverage=0.1,
        )
        strategy = AdaptiveMaMatrixAtrBracketFlip(config)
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

    def test_max_hold_bars_closes_reduce_only_position(self) -> None:
        from unittest.mock import PropertyMock, patch

        strategy = AdaptiveMaMatrixAtrBracketFlip(
            AdaptiveMaMatrixAtrBracketFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=self.bar_type,
                initial_capital=100_000,
                order_fraction=0.30,
                max_hold_bars=3,
            ),
        )
        strategy.instrument = object()
        strategy._has_pending = lambda: False
        strategy._advance = lambda bar, trade=True: None
        strategy._entry_price = 100.0
        strategy._hold_bars = 2
        strategy._stop_price = 90.0
        strategy._take_profit_price = 110.0
        strategy._trail_stop = 95.0
        strategy._extreme = 105.0
        closed: list[tuple[object, dict[str, object]]] = []
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append((instrument_id, kwargs))
        portfolio = SimpleNamespace(
            is_net_long=lambda _instrument_id: True,
            is_net_short=lambda _instrument_id: False,
        )
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio:
            mocked_portfolio.return_value = portfolio
            strategy.on_bar(_bar(self.bar_type, 100.0, 100.0, 100.0, 100.0, 3_600_000_000_000))
        self.assertEqual(closed, [(strategy.config.instrument_id, {"reduce_only": True})])
        self.assertEqual(strategy._hold_bars, 0)
        self.assertEqual(strategy._entry_price, 0.0)
        self.assertEqual(strategy._stop_price, 0.0)
        self.assertEqual(strategy._take_profit_price, 0.0)
        self.assertEqual(strategy._trail_stop, 0.0)
        self.assertEqual(strategy._extreme, 0.0)


if __name__ == "__main__":
    unittest.main()
