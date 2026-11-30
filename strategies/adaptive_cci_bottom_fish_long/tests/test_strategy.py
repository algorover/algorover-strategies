import io
import json
import unittest
from collections import deque
from contextlib import redirect_stdout
from datetime import datetime, timezone
from types import SimpleNamespace

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.adaptive_cci_bottom_fish_long import AdaptiveCciBottomFishLong
from strategies.adaptive_cci_bottom_fish_long import AdaptiveCciBottomFishLongConfig
from strategies.adaptive_cci_bottom_fish_long.strategy import adaptive_entry_level
from strategies.adaptive_cci_bottom_fish_long.strategy import cci

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar(close: float, index: int) -> Bar:
    ts = int(datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 3_600_000_000_000
    px = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=BAR_TYPE,
        open=px,
        high=Price.from_str(f"{close + 50:.2f}"),
        low=Price.from_str(f"{close - 50:.2f}"),
        close=px,
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_adaptive_level_tightens_with_history(self) -> None:
        history = deque([-60.0] * 50)
        level = adaptive_entry_level(
            history,
            -145.0,
            ((40, -90.0), (50, -70.0)),
        )
        self.assertEqual(level, -70.0)

    def test_cci_constant_window(self) -> None:
        self.assertEqual(cci((2.0, 2.0, 2.0)), 0.0)

    def test_config_constructs(self) -> None:
        config = AdaptiveCciBottomFishLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=100_000,
            order_fraction=0.30,
        )
        self.assertEqual(AdaptiveCciBottomFishLong(config).config.cci_length, 20)
        self.assertEqual(config.order_fraction, 0.30)
        self.assertFalse(hasattr(config, "notional_fraction"))

    def test_advance_smoke(self) -> None:
        strategy = AdaptiveCciBottomFishLong(
            AdaptiveCciBottomFishLongConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                initial_capital=100_000,
                order_fraction=0.30,
                cci_length=5,
                lookback_40=3,
                lookback_50=4,
                lookback_60=5,
                lookback_90=6,
                lookback_120=7,
                lookback_140=8,
                lookback_160=9,
                lookback_180=10,
            ),
        )
        for i in range(40):
            strategy._advance(_bar(50000.0 - i * 10, i), trade=False)

    def test_managed_sizing_emits_approved_event_and_scales_with_leverage(self) -> None:
        config = AdaptiveCciBottomFishLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=1_000,
            leverage=2.0,
            order_fraction=0.25,
        )
        strategy = AdaptiveCciBottomFishLong(config)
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
        config = AdaptiveCciBottomFishLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=1_000,
            order_fraction=0.25,
        )
        strategy = AdaptiveCciBottomFishLong(config)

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
        config = AdaptiveCciBottomFishLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=1_000,
            leverage=1.0,
            order_fraction=0.5,
            max_total_exposure_fraction=1.0, max_equivalent_leverage=0.1,
        )
        strategy = AdaptiveCciBottomFishLong(config)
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

        strategy = AdaptiveCciBottomFishLong(
            AdaptiveCciBottomFishLongConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                initial_capital=100_000,
                order_fraction=0.30,
                trail_offset_pct=50.0,
                max_hold_bars=3,
            ),
        )
        strategy.instrument = object()
        strategy._has_pending = lambda: False
        strategy._advance = lambda bar, trade=True: False
        strategy._peak_price = 100.0
        strategy._hold_bars = 2
        closed: list[tuple[object, dict[str, object]]] = []
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append((instrument_id, kwargs))
        portfolio = SimpleNamespace(
            is_net_long=lambda _instrument_id: True,
            is_net_short=lambda _instrument_id: False,
        )
        ts = int(datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
        px = Price.from_str("100.00")
        bar = Bar(
            bar_type=BAR_TYPE,
            open=px,
            high=px,
            low=px,
            close=px,
            volume=Quantity.from_str("10.000"),
            ts_event=ts,
            ts_init=ts,
        )
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio:
            mocked_portfolio.return_value = portfolio
            strategy.on_bar(bar)
        self.assertEqual(closed, [(strategy.config.instrument_id, {"reduce_only": True})])
        self.assertEqual(strategy._hold_bars, 0)
        self.assertEqual(strategy._peak_price, 0.0)


if __name__ == "__main__":
    unittest.main()
