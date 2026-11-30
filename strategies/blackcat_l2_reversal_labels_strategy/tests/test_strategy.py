from __future__ import annotations

import json
from pathlib import Path
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch
from unittest.mock import PropertyMock

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.objects import Price, Quantity

from strategies.blackcat_l2_reversal_labels_strategy.strategy import BlackcatL2ReversalLabelsStrategy
from strategies.blackcat_l2_reversal_labels_strategy.strategy import BlackcatL2ReversalLabelsStrategyConfig
from strategies.blackcat_l2_reversal_labels_strategy.strategy import _PineEma
from strategies.blackcat_l2_reversal_labels_strategy.strategy import _ReversalSignalState


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def _bar(open_: float, high: float, low: float, close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class BlackcatL2ReversalLabelsStrategyTest(unittest.TestCase):
    def test_discovery_exposes_one_strategy_and_config(self) -> None:
        descriptor = resolve_strategy("blackcat_l2_reversal_labels_strategy", strategies_root=Path(__file__).resolve().parents[2])

        self.assertIs(descriptor.strategy_cls, BlackcatL2ReversalLabelsStrategy)
        self.assertIs(descriptor.config_cls, BlackcatL2ReversalLabelsStrategyConfig)

    def test_source_defaults_are_representable_by_explicit_config(self) -> None:
        config = BlackcatL2ReversalLabelsStrategyConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL",
            fast_length=12,
            slow_length=26,
            signal_length=9,
            warmup_days=6,
            stop_loss_pct=8.0,
            max_hold_bars=168,
            initial_capital=1000.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )

        self.assertEqual(config.fast_length, 12)
        self.assertEqual(config.slow_length, 26)
        self.assertEqual(config.signal_length, 9)
        self.assertEqual(config.order_fraction, 0.3)
        self.assertEqual(config.stop_loss_pct, 8.0)
        self.assertEqual(config.max_hold_bars, 168)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(BlackcatL2ReversalLabelsStrategyConfig, payload["strategy"])
        market = payload["backtest"]["markets"][0]

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))
        self.assertEqual((config.fast_length, config.slow_length), (24, 6))  # Preserve the current preset ordering.
        self.assertGreaterEqual(config.warmup_days * 6, config.slow_length + config.signal_length - 1)

    def test_pine_ema_uses_an_sma_seed(self) -> None:
        ema = _PineEma(3)

        self.assertIsNone(ema.update(1.0))
        self.assertIsNone(ema.update(2.0))
        self.assertEqual(ema.update(3.0), 2.0)
        self.assertEqual(ema.update(4.0), 3.0)

    def test_signal_state_preserves_shifted_previous_crossings(self) -> None:
        state = _ReversalSignalState()

        self.assertEqual(state.update(close=95.0, macd=-1.0, signal=0.0), (False, False))
        self.assertEqual(state.update(close=100.0, macd=0.1, signal=0.0), (False, False))
        self.assertEqual(state.update(close=80.0, macd=-0.2, signal=0.0), (False, False))
        self.assertEqual(state.update(close=90.0, macd=0.5, signal=0.0), (True, False))
        self.assertEqual(state.update(close=90.0, macd=-0.5, signal=0.0), (False, True))

    def test_signal_requires_a_prior_matching_crossing(self) -> None:
        bullish = _ReversalSignalState()
        bearish = _ReversalSignalState()

        bullish.update(close=100.0, macd=-1.0, signal=0.0)
        bearish.update(close=100.0, macd=1.0, signal=0.0)
        self.assertEqual(bullish.update(close=90.0, macd=1.0, signal=0.0), (False, False))
        self.assertEqual(bearish.update(close=110.0, macd=-1.0, signal=0.0), (False, False))

    def _managed_strategy(self) -> BlackcatL2ReversalLabelsStrategy:
        strategy = BlackcatL2ReversalLabelsStrategy(
            BlackcatL2ReversalLabelsStrategyConfig(
                instrument_id="BTCUSDT-PERP.BINANCE",
                bar_type="BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL",
                initial_capital=1000.0,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
            ),
        )
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: SimpleNamespace(as_double=lambda: round(raw, 3)),
        )
        return strategy

    def test_managed_sizing_counts_current_and_reserved_exposure(self) -> None:
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.blackcat_l2_reversal_labels_strategy.strategy.sizing_snapshot",
                return_value=(1000.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = strategy._qty(100.0)
        self.assertEqual(quantity.as_double(), 1.5)
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["event"], "order_sizing.approved")
        self.assertEqual(payload["context"]["current_equity"], 1000.0)

        for snapshot in ((1000.0, 800.0, 0.0), (1000.0, 0.0, 800.0)):
            output = StringIO()
            with (
                patch(
                    "strategies.blackcat_l2_reversal_labels_strategy.strategy.sizing_snapshot",
                    return_value=snapshot,
                ),
                redirect_stdout(output),
            ):
                self.assertIsNone(strategy._qty(100.0))
            payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
            self.assertEqual(payload["error"]["code"], "order_sizing_exposure_limit_exceeded")

    def test_reversal_submitted_quantity_includes_close_and_managed_target(self) -> None:
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.blackcat_l2_reversal_labels_strategy.strategy.sizing_snapshot",
                return_value=(1000.0, 100.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = strategy._qty(100.0, close_quantity=0.25)
        self.assertAlmostEqual(quantity.as_double(), 1.75)

    def test_minimum_and_precision_rejections_use_shared_codes(self) -> None:
        strategy = self._managed_strategy()
        strategy.instrument.min_quantity = SimpleNamespace(as_double=lambda: 2.0)
        output = StringIO()
        with (
            patch(
                "strategies.blackcat_l2_reversal_labels_strategy.strategy.sizing_snapshot",
                return_value=(1000.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(100.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["event"], "order_sizing.rejected")
        self.assertEqual(payload["error"]["code"], "order_size_below_minimum")
        self.assertEqual(payload["error"]["effect"], "known_no_effect")
        self.assertFalse(payload["error"]["retry_safe"])
        self.assertEqual(payload["error"]["recovery"], "correct_input")

        strategy = self._managed_strategy()
        strategy.instrument.make_qty = lambda *_args, **_kwargs: (_ for _ in ()).throw(
            ValueError("precision rejection"),
        )
        output = StringIO()
        with (
            patch(
                "strategies.blackcat_l2_reversal_labels_strategy.strategy.sizing_snapshot",
                return_value=(1000.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(100.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_quantity_invalid")

    def test_adverse_stop_uses_actual_position_and_reduce_only_close(self) -> None:
        strategy = self._managed_strategy()
        strategy._update_macd = lambda close: (1.0, 0.0)
        strategy._signal_state.update = lambda **kwargs: (False, False)
        position = SimpleNamespace(avg_px_open=100.0)
        cache = SimpleNamespace(
            positions_open=lambda **kwargs: [position],
            orders_open=lambda **kwargs: [],
            orders_inflight=lambda **kwargs: [],
        )
        portfolio = SimpleNamespace(
            is_net_long=lambda _instrument_id: True,
            is_net_short=lambda _instrument_id: False,
        )
        closed: list[tuple[object, dict[str, object]]] = []
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append(
            (instrument_id, kwargs),
        )
        with (
            patch.object(type(strategy), "cache", new_callable=PropertyMock) as mocked_cache,
            patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio,
        ):
            mocked_cache.return_value = cache
            mocked_portfolio.return_value = portfolio
            strategy._process_bar(
                _bar(89.0, 91.0, 88.0, 90.0, 1),
                trade=True,
            )
        self.assertEqual(closed, [(strategy.config.instrument_id, {"reduce_only": True})])

    def test_package_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            text = source.read_text(encoding="utf-8")
            self.assertTrue(text.isascii(), source)


if __name__ == "__main__":
    unittest.main()
