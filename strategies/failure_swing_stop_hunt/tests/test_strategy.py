import ast
import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import MethodType
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price
from nautilus_trader.model.objects import Quantity

from strategies.failure_swing_stop_hunt import FailureSwingStopHunt
from strategies.failure_swing_stop_hunt import FailureSwingStopHuntConfig
from strategies.failure_swing_stop_hunt import strategy as strategy_module


PACKAGE = Path(__file__).resolve().parents[1]
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")


def _bar(open_, high, low, close, *, index):
    ts = 1_767_225_600_000_000_000 + index * 3_600_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


def _preset():
    return json.loads((PACKAGE / "configs" / "default.json").read_text(encoding="utf-8"))


def _config(**overrides):
    values = {**_preset()["strategy"], **overrides}
    values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
    values["bar_type"] = BarType.from_str(values["bar_type"])
    return FailureSwingStopHuntConfig(**values)


def _fast(**overrides):
    """Small window so signal tests do not need 86 bars."""
    params = {"sr_period": 3, "ema_period": 3, "volatility_threshold_pct": 0.01}
    params.update(overrides)
    return FailureSwingStopHunt(_config(**params))


def _inside(high, low, close=None):
    """One valid bar whose high and low are the support/resistance samples."""
    price = high if close is None else close
    return (price, high, low, price)


class SignalTests(unittest.TestCase):
    def _feed(self, strategy, bars):
        last = (False, False)
        for index, bar in enumerate(bars):
            last = strategy._consume(_bar(*bar, index=index))
        return last

    def test_flat_resistance_failed_break_is_short(self):
        # Oldest bar is high[5]. Both previous resistance windows max at 12.
        prior = [
            _inside(12, 9),
            _inside(12, 9),
            _inside(11, 9),
            _inside(12, 9),
            _inside(10, 9),
        ]
        signal = (12, 12, 10, 11)
        long_sig, short_sig = self._feed(_fast(), prior + [signal])
        self.assertEqual((long_sig, short_sig), (False, True))

    def test_flat_support_failed_break_is_long(self):
        prior = [
            _inside(20, 20),
            _inside(20, 8),
            _inside(20, 8),
            _inside(20, 9),
            _inside(20, 15),
        ]
        signal = (8, 19, 8, 9)
        long_sig, short_sig = self._feed(_fast(), prior + [signal])
        self.assertEqual((long_sig, short_sig), (True, False))

    def test_moved_level_does_not_enter(self):
        prior = [_inside(high, 8) for high in (14, 12, 12, 11, 9)]
        signal = (12, 12, 11, 11.5)
        self.assertEqual(self._feed(_fast(), prior + [signal]), (False, False))

    def test_near_ema_is_filtered(self):
        strategy = _fast(volatility_threshold_pct=50)
        prior = [
            _inside(12, 9),
            _inside(12, 9),
            _inside(11, 9),
            _inside(12, 9),
            _inside(10, 9),
        ]
        signal = (12, 12, 10, 11)
        self.assertEqual(self._feed(strategy, prior + [signal]), (False, False))

    def test_both_sides_keep_the_later_long_entry(self):
        prior = [
            _inside(12, 8),
            _inside(12, 9),
            _inside(11, 8),
            _inside(12, 8),
            _inside(10, 10),
        ]
        signal = (12, 12, 8, 10)
        self.assertEqual(self._feed(_fast(), prior + [signal]), (True, False))

    def test_allow_short_false_drops_short_only(self):
        prior = [
            _inside(12, 9),
            _inside(12, 9),
            _inside(11, 9),
            _inside(12, 9),
            _inside(10, 9),
        ]
        signal = (12, 12, 10, 11)
        self.assertEqual(
            self._feed(_fast(allow_short=False), prior + [signal]),
            (False, False),
        )

    def test_ema_matches_pine_recursive_seed(self):
        indicator = ExponentialMovingAverage(3)
        alpha = 2.0 / 4.0
        value = 0.0
        for index, price in enumerate((10.0, 11.0, 12.0, 13.0)):
            indicator.update_raw(price)
            value = price if index == 0 else alpha * price + (1.0 - alpha) * value
            self.assertAlmostEqual(indicator.value, value)


def _exit_stub(*, avg=100.0, volatility=0.05, tp_line=105.0, positions=True):
    stub = SimpleNamespace(
        config=_fast().config,
        _volatility=volatility,
        _tp_line=tp_line,
        id="S-1",
        cache=SimpleNamespace(
            positions_open=lambda **kwargs: (
                [SimpleNamespace(avg_px_open=avg)] if positions else []
            ),
        ),
    )
    return stub


class ExitTests(unittest.TestCase):
    def test_long_stop_and_take_profit_are_strict(self):
        stub = _exit_stub()
        # stop = 100 * (1 - 0.02 - 0.05 * 0.02) = 97.9
        self.assertFalse(FailureSwingStopHunt._risk_exit(stub, long=True, high=105.0, low=97.9))
        self.assertTrue(FailureSwingStopHunt._risk_exit(stub, long=True, high=105.0, low=97.89))
        self.assertTrue(FailureSwingStopHunt._risk_exit(stub, long=True, high=105.01, low=100.0))

    def test_short_stop_uses_widened_average(self):
        stub = _exit_stub(tp_line=95.0)
        # stop = 100 * (1 + 0.02 + 0.001) = 102.1
        self.assertFalse(FailureSwingStopHunt._risk_exit(stub, long=False, high=102.1, low=95.0))
        self.assertTrue(FailureSwingStopHunt._risk_exit(stub, long=False, high=102.11, low=95.0))
        self.assertTrue(FailureSwingStopHunt._risk_exit(stub, long=False, high=100.0, low=94.99))

    def test_open_position_without_average_is_closed(self):
        stub = _exit_stub(positions=False)
        self.assertTrue(FailureSwingStopHunt._risk_exit(stub, long=True, high=1.0, low=1.0))


class ContractTests(unittest.TestCase):
    def test_config_defaults_match_the_source_inputs(self):
        strategy = FailureSwingStopHunt(_config())
        self.assertEqual(strategy.config.sr_period, 84)
        self.assertEqual(strategy.config.ema_period, 120)
        self.assertEqual(strategy.config.volatility_threshold_pct, 5.0)
        self.assertEqual(strategy.config.tp_volatility_coefficient, 0.05)
        self.assertEqual(strategy.config.sl_volatility_coefficient, 0.02)
        self.assertEqual(strategy.config.stop_loss_pct, 2.0)
        self.assertTrue(strategy.config.allow_short)
        self.assertEqual(strategy.config.order_fraction, 0.84)

    def test_invalid_config_rejected(self):
        rejected = (
            {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
            {"max_total_exposure_fraction": 1.5},
            {"leverage": 0.5},
            {"max_equivalent_leverage": 0.5},
            {"stop_loss_pct": 0.05},
            {"stop_loss_pct": 100.0},
            {"bar_type": "ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"},
        )
        for overrides in rejected:
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    FailureSwingStopHunt(_config(**overrides))

    def test_sizing_uses_the_exposure_snapshot(self):
        tree = ast.parse((PACKAGE / "strategy.py").read_text(encoding="utf-8"))
        calls = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "capital_fraction_decision"
        ]
        self.assertEqual(len(calls), 1)
        keywords = {keyword.arg for keyword in calls[0].keywords}
        self.assertTrue({
            "current_equity",
            "current_gross_exposure",
            "reserved_open_order_exposure",
            "max_equivalent_leverage",
        } <= keywords)
        names = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
        self.assertFalse(names & {"balance_total", "balance_free", "account_for_venue"})

    def test_sizing_approval_is_linear_in_leverage(self):
        preset = _preset()["strategy"]

        def size(**overrides):
            config = SimpleNamespace(**{**preset, **overrides})
            stub = SimpleNamespace(
                config=config,
                portfolio=object(),
                cache=object(),
                instrument=SimpleNamespace(
                    multiplier=2.0,
                    min_quantity=0.01,
                    min_notional=1.0,
                    make_qty=lambda raw, round_down: int(raw * 100) / 100,
                ),
            )
            snapshot = SimpleNamespace(
                current_equity=config.initial_capital,
                current_gross_exposure=0.0,
                reserved_open_order_exposure=0.0,
            )
            with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot):
                return FailureSwingStopHunt._qty(stub, 100.0)

        one = size()
        two = size(leverage=2.0, max_equivalent_leverage=2.0)
        expected = preset["initial_capital"] * preset["order_fraction"] / (100.0 * 2.0)
        self.assertAlmostEqual(float(one), expected, places=2)
        self.assertAlmostEqual(float(two), expected * 2, places=2)

    def test_sizing_rejects_position_reservation_and_equity_loss(self):
        preset = _preset()["strategy"]
        cap = preset["initial_capital"] * preset["max_equivalent_leverage"]
        cases = (
            {"current_gross_exposure": cap},
            {"reserved_open_order_exposure": cap},
        )
        for snapshot_overrides in cases:
            with self.subTest(snapshot_overrides=snapshot_overrides):
                config = SimpleNamespace(**preset)
                stub = SimpleNamespace(
                    config=config,
                    portfolio=object(),
                    cache=object(),
                    instrument=SimpleNamespace(
                        multiplier=2.0,
                        min_quantity=0.01,
                        min_notional=1.0,
                        make_qty=lambda raw, round_down: int(raw * 100) / 100,
                    ),
                )
                fields = {
                    "current_equity": preset["initial_capital"],
                    "current_gross_exposure": 0.0,
                    "reserved_open_order_exposure": 0.0,
                }
                fields.update(snapshot_overrides)
                snapshot = SimpleNamespace(**fields)
                output = io.StringIO()
                with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot):
                    with redirect_stdout(output):
                        quantity = FailureSwingStopHunt._qty(stub, 100.0)
                self.assertIsNone(quantity)
                event = json.loads(output.getvalue().split("EDGE_EVENT ", 1)[1])
                self.assertEqual(event["event"], "order_sizing.rejected")
                self.assertEqual(event["error"]["code"], "order_sizing_exposure_limit_exceeded")
                self.assertEqual(event["error"]["effect"], "known_no_effect")
                self.assertFalse(event["error"]["retry_safe"])
                self.assertEqual(event["error"]["recovery"], "correct_input")

    def test_preset_matches_manifest_contract(self):
        preset = _preset()
        strategy = FailureSwingStopHunt(_config())
        manifest = json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
        profile = manifest["execution_profile"]
        for venue in preset["backtest"]["venues"].values():
            self.assertEqual(strategy.config.initial_capital, venue["starting_balance"])
            self.assertEqual(strategy.config.leverage, venue["default_leverage"])
            self.assertEqual(strategy.config.leverage, profile["default_leverage"])
        self.assertGreaterEqual(profile["maximum_supported_leverage"], strategy.config.leverage)
        self.assertTrue(profile["shorting_required"])
        self.assertLessEqual(strategy.config.order_fraction, strategy.config.max_total_exposure_fraction)
        self.assertLessEqual(strategy.config.max_total_exposure_fraction, 1)
        definitions = {item["name"]: item for item in manifest["parameter_definitions"]}
        self.assertEqual(set(definitions), set(preset["strategy"]))
        for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
            self.assertEqual(definitions[name]["role"], "public_runtime")
            self.assertTrue(definitions[name]["editable"])
        envelope = definitions["max_total_exposure_fraction"]
        self.assertEqual(envelope["role"], "strategy_private")
        self.assertFalse(envelope["editable"])
        self.assertGreater(definitions["stop_loss_pct"]["constraints"]["minimum"], 0)
        kinds = {item["kind"] for item in manifest["risk_controls"]}
        self.assertTrue({"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds)
        self.assertEqual(manifest["distribution"], "all")
        admission = manifest["v2_admission"]
        self.assertEqual(admission["consumption_status"], "publishable")
        self.assertTrue(all(
            admission["checks"][name]["result"] == "passed"
            for name in ("position_control", "risk_exit", "exception_protection", "declaration_consistency")
        ))


def _behavior(*, long=False, short=False, avg=100.0, record=True, pending=False, signal=(False, False)):
    calls = []
    live = {
        "long": long,
        "short": short,
        "pending": pending,
        "signal": signal,
        "positions": [SimpleNamespace(avg_px_open=avg)] if (long or short) and record else [],
    }
    stub = SimpleNamespace(
        id="S-1",
        signal_bar_type="BT",
        instrument=object(),
        config=SimpleNamespace(instrument_id="X-PERP.BINANCE"),
        portfolio=SimpleNamespace(
            is_net_long=lambda instrument: live["long"],
            is_net_short=lambda instrument: live["short"],
        ),
        cache=SimpleNamespace(positions_open=lambda **kwargs: live["positions"]),
        _exit_pending=False,
        _deferred_entry=None,
        _volatility=0.0,
        _tp_line=0.0,
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda instrument: calls.append(("cancel",)),
        close_all_positions=lambda instrument, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)) or True,
    )

    def consume(bar):
        stub._volatility = 0.0
        stub._tp_line = 105.0
        return live["signal"]

    stub._consume = consume
    for name in ("_risk_exit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(FailureSwingStopHunt, name), stub))
    stub._risk_exit = lambda **kwargs: live.get("exit", False)
    return stub, calls, live


def _price_bar():
    return SimpleNamespace(
        bar_type="BT",
        open=SimpleNamespace(as_double=lambda: 100.0),
        high=SimpleNamespace(as_double=lambda: 101.0),
        low=SimpleNamespace(as_double=lambda: 99.0),
        close=SimpleNamespace(as_double=lambda: 100.0),
    )


class BehaviorTests(unittest.TestCase):
    def test_flat_signal_enters(self):
        stub, calls, _live = _behavior(signal=(True, False))
        FailureSwingStopHunt.on_bar(stub, _price_bar())
        self.assertEqual(calls, [("enter", OrderSide.BUY, 100.0)])

    def test_reversal_closes_before_opening(self):
        stub, calls, live = _behavior(short=True, signal=(True, False))
        FailureSwingStopHunt.on_bar(stub, _price_bar())
        self.assertEqual(calls, [("close", True)])
        self.assertEqual(stub._deferred_entry, (OrderSide.BUY, 100.0))
        live.update(long=False, short=False, positions=[])
        FailureSwingStopHunt.on_position_closed(stub, SimpleNamespace(instrument_id="X-PERP.BINANCE"))
        self.assertEqual([call for call in calls if call[0] == "enter"], [("enter", OrderSide.BUY, 100.0)])

    def test_risk_exit_does_not_enter_on_the_same_bar(self):
        stub, calls, live = _behavior(long=True, signal=(False, True))
        live["exit"] = True
        FailureSwingStopHunt.on_bar(stub, _price_bar())
        self.assertEqual(calls, [("cancel",), ("close", True)])
        self.assertTrue(stub._exit_pending)

    def test_pending_order_blocks_entry(self):
        stub, calls, _live = _behavior(pending=True, signal=(True, False))
        FailureSwingStopHunt.on_bar(stub, _price_bar())
        self.assertEqual(calls, [])

    def test_on_stop_cancels_and_closes_reduce_only(self):
        stub, calls, _live = _behavior(long=True)
        stub.unsubscribe_bars = lambda bar_type: calls.append(("unsubscribe",))
        FailureSwingStopHunt.on_stop(stub)
        self.assertEqual(calls, [("cancel",), ("close", True), ("unsubscribe",)])


if __name__ == "__main__":
    unittest.main()
