import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity
from algorover_backtest_core.discovery import resolve_strategy

from strategies.bb_rsi_band_pct_bracket_flip import (
    BbRsiBandPctBracketFlip,
    BbRsiBandPctBracketFlipConfig,
)


def _bar(close: float, ts: int, spread: float = 20.0) -> Bar:
    bar_type = BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + spread:.2f}"),
        low=Price.from_str(f"{close - spread:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def _config(self, **overrides):
        values = {
            "instrument_id": InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            "initial_capital": 100.0,
            "leverage": 1.0,
            "order_fraction": 0.3,
            "max_total_exposure_fraction": 1.0,
            "max_equivalent_leverage": 1.0,
        }
        values.update(overrides)
        return BbRsiBandPctBracketFlipConfig(**values)

    def test_config_constructs(self) -> None:
        config = self._config()
        strategy = BbRsiBandPctBracketFlip(config)
        self.assertEqual(strategy.config.bb_length, 20)
        self.assertEqual(strategy.config.rsi_length, 14)
        self.assertEqual(strategy.config.stop_loss_pct, 4.0)
        self.assertEqual(strategy.config.take_profit_pct, 8.0)

    def test_advance_synthetic_bars(self) -> None:
        config = self._config()
        strategy = BbRsiBandPctBracketFlip(config)
        price = 3000.0
        for i in range(40):
            price += 12.0 if i % 5 == 0 else -6.0
            strategy._advance(_bar(price, (i + 1) * 3_600_000_000_000), trade=False)
        self.assertTrue(strategy._rsi.initialized)
        self.assertGreaterEqual(len(strategy._closes), 20)

    def _managed_strategy(self):
        strategy = BbRsiBandPctBracketFlip(self._config())
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def test_managed_sizing_uses_exposure_and_emits_approval(self):
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bb_rsi_band_pct_bracket_flip.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = strategy._qty(10.0)
        self.assertEqual(quantity.as_double(), 1.5)
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["event"], "order_sizing.approved")
        self.assertEqual(payload["context"]["target_notional"], 30.0)

    def test_exposure_and_precision_rejections_use_shared_codes(self):
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bb_rsi_band_pct_bracket_flip.strategy.sizing_snapshot",
                return_value=(100.0, 80.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_sizing_exposure_limit_exceeded")

        strategy = self._managed_strategy()
        strategy.instrument.make_qty = lambda raw, round_down: (_ for _ in ()).throw(ValueError("precision rejected"))
        output = StringIO()
        with (
            patch(
                "strategies.bb_rsi_band_pct_bracket_flip.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_quantity_invalid")

    def test_brackets_preserve_real_stop_and_target(self):
        strategy = self._managed_strategy()
        strategy._set_brackets(100.0, long=True)
        self.assertTrue(strategy._bracket_hit(100.0, 95.0, long=True))
        self.assertTrue(strategy._bracket_hit(109.0, 100.0, long=True))

    def test_package_discovery_and_version(self):
        resolved = resolve_strategy(
            "bb_rsi_band_pct_bracket_flip",
            strategies_root=Path(__file__).parents[2],
        )
        self.assertEqual(resolved.strategy_cls, BbRsiBandPctBracketFlip)


if __name__ == "__main__":
    unittest.main()
