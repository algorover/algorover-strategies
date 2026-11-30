from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import PropertyMock, patch

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.objects import Price, Quantity

from strategies.adaptive_bollinger_risk.strategy import AdaptiveBollingerRisk
from strategies.adaptive_bollinger_risk.strategy import AdaptiveBollingerRiskConfig


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
BAR_TYPE = BarType.from_str("HYPEUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")


def _bar(close: float, index: int) -> Bar:
    ts = index * 7_200_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close:.2f}"),
        low=Price.from_str(f"{close:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.0"),
        ts_event=ts,
        ts_init=ts,
    )


class AdaptiveBollingerRiskTest(unittest.TestCase):
    def test_discovery_exposes_one_strategy_and_config(self) -> None:
        descriptor = resolve_strategy(
            "adaptive_bollinger_risk",
            strategies_root=PACKAGE_ROOT.parent,
        )

        self.assertIs(descriptor.strategy_cls, AdaptiveBollingerRisk)
        self.assertIs(descriptor.config_cls, AdaptiveBollingerRiskConfig)

    def test_current_preset_preserves_reviewed_inputs(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(AdaptiveBollingerRiskConfig, payload["strategy"])

        self.assertEqual(config.bb_length, 14)
        self.assertEqual(config.bb_stddev, 1.5)
        self.assertTrue(config.use_ema)
        self.assertEqual(config.ema_length, 56)
        self.assertFalse(config.use_trailing_stop)
        self.assertTrue(config.use_sl)
        self.assertFalse(config.use_tp)
        self.assertEqual(config.sl_dollars, 300.0)
        self.assertEqual(config.tp_dollars, 1000.0)
        self.assertTrue(config.use_bars_till_close)
        self.assertEqual(config.bars_till_close, 30)
        self.assertNotIn("trade_size", payload["strategy"])
        self.assertEqual(config.initial_capital, 100000)
        self.assertEqual(config.leverage, 1.0)
        self.assertEqual(config.order_fraction, 0.3)
        self.assertEqual(config.max_total_exposure_fraction, 1.0)

    def test_entry_signal_preserves_direction_and_candle_rules(self) -> None:
        common = {
            "previous_ema": 100.0,
            "current_open": 100.0,
            "use_ema": True,
        }
        sell = AdaptiveBollingerRisk._entry_side(
            previous_open=100.0,
            previous_close=112.0,
            previous_upper=110.0,
            previous_lower=90.0,
            current_close=99.0,
            current_ema=99.0,
            **common,
        )
        buy = AdaptiveBollingerRisk._entry_side(
            previous_open=100.0,
            previous_close=88.0,
            previous_upper=110.0,
            previous_lower=90.0,
            current_close=101.0,
            current_ema=101.0,
            **common,
        )

        self.assertEqual(sell, OrderSide.SELL)
        self.assertEqual(buy, OrderSide.BUY)

    def test_ema_filter_can_disable_an_otherwise_valid_signal(self) -> None:
        side = AdaptiveBollingerRisk._entry_side(
            previous_open=100.0,
            previous_close=88.0,
            previous_upper=110.0,
            previous_lower=90.0,
            previous_ema=100.0,
            current_open=100.0,
            current_close=101.0,
            current_ema=99.0,
            use_ema=True,
        )

        self.assertIsNone(side)

    def test_managed_sizing_emits_approved_event_and_scales_with_leverage(self) -> None:
        config = AdaptiveBollingerRiskConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            initial_capital=1_000,
            leverage=2.0,
            order_fraction=0.25,
        )
        strategy = AdaptiveBollingerRisk(config)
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
        config = AdaptiveBollingerRiskConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            initial_capital=1_000,
            order_fraction=0.25,
        )
        strategy = AdaptiveBollingerRisk(config)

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
        config = AdaptiveBollingerRiskConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            initial_capital=1_000,
            leverage=1.0,
            order_fraction=0.5,
            max_total_exposure_fraction=1.0, max_equivalent_leverage=0.1,
        )
        strategy = AdaptiveBollingerRisk(config)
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

    def test_dollar_stop_closes_reduce_only_position(self) -> None:
        strategy = AdaptiveBollingerRisk(
            AdaptiveBollingerRiskConfig(
                instrument_id=InstrumentId.from_str("HYPEUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                initial_capital=100_000,
                order_fraction=0.3,
                sl_dollars=300.0,
            ),
        )
        strategy.instrument = object()
        strategy._update_indicators_and_history = lambda bar: None
        strategy._indicators_ready = lambda: True
        strategy._entry_price = 1000.0
        strategy._was_position_open = True
        strategy._bars_since_entry = 0
        closed: list[tuple[object, dict[str, object]]] = []
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append(
            (instrument_id, kwargs)
        )
        cache = SimpleNamespace(
            orders_open=lambda **kwargs: False,
            orders_inflight=lambda **kwargs: False,
        )
        portfolio = SimpleNamespace(
            is_net_long=lambda _instrument_id: True,
            is_net_short=lambda _instrument_id: False,
        )
        with (
            patch.object(type(strategy), "cache", new_callable=PropertyMock) as mocked_cache,
            patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio,
        ):
            mocked_cache.return_value = cache
            mocked_portfolio.return_value = portfolio
            strategy.on_bar(_bar(690.0, 0))
        self.assertEqual(closed, [(strategy.config.instrument_id, {"reduce_only": True})])

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            text = source.read_text(encoding="utf-8")
            self.assertTrue(text.isascii(), source)


if __name__ == "__main__":
    unittest.main()
