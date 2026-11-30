import unittest
import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bb_rsi_adx_basis_pct_bracket_flip import BbRsiAdxBasisPctBracketFlip, BbRsiAdxBasisPctBracketFlipConfig


class PackageTests(unittest.TestCase):
    def _config(self, **overrides):
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            "initial_capital": 100.0,
            "leverage": 1.0,
            "order_fraction": 0.3,
            "max_total_exposure_fraction": 1.0,
            "max_equivalent_leverage": 1.0,
        }
        values.update(overrides)
        return BbRsiAdxBasisPctBracketFlipConfig(**values)

    def test_config_constructs(self) -> None:
        config = self._config()
        strategy = BbRsiAdxBasisPctBracketFlip(config)
        self.assertEqual(strategy.config.order_fraction, 0.30)

    def test_advance_numeric_path(self) -> None:
        config = self._config()
        strategy = BbRsiAdxBasisPctBracketFlip(config)
        bar_type = config.bar_type
        close = 400.0
        for index in range(60):
            close += 0.2 if index % 2 == 0 else -0.1
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 0.15:.4f}"),
                high=Price.from_str(f"{close + 0.5:.4f}"),
                low=Price.from_str(f"{close - 0.5:.4f}"),
                close=Price.from_str(f"{close:.4f}"),
                volume=Quantity.from_str("25"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            result = strategy._advance(bar, trade=False)
            self.assertIsNotNone(result)

    def _managed_strategy(self):
        strategy = BbRsiAdxBasisPctBracketFlip(self._config())
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def test_managed_sizing_uses_contract_multiplier_and_emits_approval(self):
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bb_rsi_adx_basis_pct_bracket_flip.strategy.sizing_snapshot",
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

    def test_existing_or_reserved_exposure_rejects_new_entry(self):
        strategy = self._managed_strategy()
        for snapshot in ((100.0, 80.0, 0.0), (100.0, 0.0, 80.0)):
            output = StringIO()
            with (
                patch(
                    "strategies.bb_rsi_adx_basis_pct_bracket_flip.strategy.sizing_snapshot",
                    return_value=snapshot,
                ),
                redirect_stdout(output),
            ):
                self.assertIsNone(strategy._qty(10.0))
            payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
            self.assertEqual(
                payload["error"]["code"], "order_sizing_exposure_limit_exceeded"
            )

    def test_minimum_and_rounding_failures_preserve_shared_codes(self):
        strategy = self._managed_strategy()
        strategy.instrument.min_quantity = Quantity.from_str("1.501")
        output = StringIO()
        with (
            patch(
                "strategies.bb_rsi_adx_basis_pct_bracket_flip.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_size_below_minimum")

        strategy.instrument.min_quantity = None
        strategy.instrument.make_qty = lambda raw, round_down: (_ for _ in ()).throw(
            ValueError("precision rejected")
        )
        output = StringIO()
        with (
            patch(
                "strategies.bb_rsi_adx_basis_pct_bracket_flip.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_quantity_invalid")

    def test_package_discovery_and_version(self):
        resolved = resolve_strategy(
            "bb_rsi_adx_basis_pct_bracket_flip",
            strategies_root=Path(__file__).parents[2],
        )
        self.assertEqual(resolved.strategy_cls, BbRsiAdxBasisPctBracketFlip)


if __name__ == "__main__":
    unittest.main()
