import importlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from strategies.atr_based_trailing_stop import ATRBasedTrailingStop
from strategies.atr_based_trailing_stop import ATRBasedTrailingStopConfig
from strategies.atr_based_trailing_stop.strategy import _AtrTrailingStopState
from strategies.atr_based_trailing_stop.strategy import _PineAtr
from strategies.atr_based_trailing_stop.strategy import _stop_was_crossed


class ATRBasedTrailingStopTests(unittest.TestCase):
    def test_fmz_source_defaults_are_preserved_by_explicit_config(self):
        config = ATRBasedTrailingStopConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000,
            order_fraction=0.3,
        )
        strategy = ATRBasedTrailingStop(config)

        self.assertEqual(strategy.config.atr_period, 10)
        self.assertEqual(strategy.config.atr_multiplier, 3.0)
        self.assertTrue(strategy.config.change_atr)
        self.assertEqual(strategy.config.order_fraction, 0.3)

    def test_direction_changes_emit_symmetric_signals(self):
        state = _AtrTrailingStopState(atr_period=1, atr_multiplier=1.0, change_atr=True)

        outputs = [
            state.update(11.0, 9.0, 10.0),
            state.update(8.0, 7.0, 7.5),
            state.update(13.0, 11.0, 12.0),
        ]

        self.assertEqual(outputs[0][:3], (False, False, 1))
        self.assertEqual(outputs[1][:3], (False, True, -1))
        self.assertEqual(outputs[2][:3], (True, False, 1))

    def test_atr_switch_preserves_the_source_first_bar_difference(self):
        pine_atr = _PineAtr(period=2, use_wilder=True)
        simple_tr = _PineAtr(period=2, use_wilder=False)

        self.assertIsNone(pine_atr.update(11.0, 9.0, 10.0))
        self.assertIsNone(simple_tr.update(11.0, 9.0, 10.0))
        self.assertEqual(pine_atr.update(13.0, 10.0, 12.0), 2.5)
        self.assertIsNone(simple_tr.update(13.0, 10.0, 12.0))
        self.assertEqual(simple_tr.update(12.0, 8.0, 9.0), 3.5)

    def test_band_stop_crossing_is_symmetric(self):
        self.assertTrue(
            _stop_was_crossed(
                is_long=True,
                is_short=False,
                high=102.0,
                low=98.5,
                up_band=100.0,
                down_band=104.0,
            ),
        )
        self.assertTrue(
            _stop_was_crossed(
                is_long=False,
                is_short=True,
                high=105.5,
                low=101.0,
                up_band=99.0,
                down_band=104.0,
            ),
        )
        self.assertFalse(
            _stop_was_crossed(
                is_long=True,
                is_short=False,
                high=103.0,
                low=99.5,
                up_band=100.0,
                down_band=104.0,
            ),
        )

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw_config = payload["strategy"]
        strategy_config = ATRBasedTrailingStopConfig(
            **{
                **raw_config,
                "instrument_id": InstrumentId.from_str(raw_config["instrument_id"]),
                "bar_type": BarType.from_str(raw_config["bar_type"]),
            },
        )
        market = payload["backtest"]["markets"][0]

        self.assertEqual(str(strategy_config.instrument_id), market["instrument_id"])
        self.assertEqual(str(strategy_config.bar_type), market["bar_type"])
        self.assertEqual(strategy_config.bar_type.instrument_id, strategy_config.instrument_id)
        self.assertGreaterEqual(strategy_config.warmup_days, strategy_config.atr_period)
        self.assertEqual(strategy_config.order_fraction, 0.3)

    def test_local_discovery_resolves_exact_package_exports(self):
        descriptor = resolve_strategy(
            "atr_based_trailing_stop",
            strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertIs(descriptor.config_cls, ATRBasedTrailingStopConfig)
        self.assertIs(descriptor.strategy_cls, ATRBasedTrailingStop)

    def test_existing_position_or_reserved_order_blocks_another_entry(self):
        kwargs = dict(
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
            price=100.0,
            contract_multiplier=1.0,
            current_equity=100000.0,
        )
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(current_gross_exposure=80000.0, reserved_open_order_exposure=0.0, **kwargs)
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(current_gross_exposure=0.0, reserved_open_order_exposure=80000.0, **kwargs)

    def test_leverage_scales_target_notional(self):
        base = capital_fraction_decision(
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=2.0,
            price=100.0,
            contract_multiplier=1.0,
            current_equity=100000.0,
            current_gross_exposure=0.0,
            reserved_open_order_exposure=0.0,
        )
        leveraged = capital_fraction_decision(
            initial_capital=100000.0,
            leverage=2.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=2.0,
            price=100.0,
            contract_multiplier=1.0,
            current_equity=100000.0,
            current_gross_exposure=0.0,
            reserved_open_order_exposure=0.0,
        )
        self.assertEqual(base.target_notional, 30000.0)
        self.assertEqual(leveraged.target_notional, 60000.0)


class MarketplaceInstallContractTest(unittest.TestCase):
    def test_loads_when_installed_under_marketplace_slug(self) -> None:
        installed_name = "atr_based_trailing_stop_f43a735a"
        source = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "strategies"
            shutil.copytree(
                source,
                root / installed_name,
                ignore=shutil.ignore_patterns("tests", "__pycache__", "*.pyc", ".descriptor"),
            )
            (root / "__init__.py").write_text("", encoding="utf-8")
            saved = {
                key: sys.modules.pop(key)
                for key in list(sys.modules)
                if key == "strategies" or key.startswith("strategies.")
            }
            sys.path.insert(0, str(root.parent))
            try:
                importlib.invalidate_caches()
                module = importlib.import_module(f"strategies.{installed_name}")
                self.assertEqual(module.ATRBasedTrailingStop.__name__, "ATRBasedTrailingStop")
                self.assertEqual(
                    module.ATRBasedTrailingStop.__module__,
                    f"strategies.{installed_name}.strategy",
                )
            finally:
                sys.path.remove(str(root.parent))
                for key in list(sys.modules):
                    if key == "strategies" or key.startswith("strategies."):
                        del sys.modules[key]
                sys.modules.update(saved)
                importlib.invalidate_caches()


if __name__ == "__main__":
    unittest.main()
