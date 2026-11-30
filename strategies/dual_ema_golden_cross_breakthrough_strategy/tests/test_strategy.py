import ast
import json
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_ema_golden_cross_breakthrough_strategy import (
    DualEmaGoldenCrossBreakthrough,
)
from strategies.dual_ema_golden_cross_breakthrough_strategy import (
    DualEmaGoldenCrossBreakthroughConfig,
)


from strategies.dual_ema_golden_cross_breakthrough_strategy import strategy as strategy_module

PACKAGE_DIR = Path(__file__).resolve().parents[1]
PACKAGE = PACKAGE_DIR
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
STRATEGY_CLS = DualEmaGoldenCrossBreakthrough
SIZING = "_qty"


class DualEmaGoldenCrossBreakthroughTests(unittest.TestCase):
    def make_config(self, **overrides):
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            "fast_zlema_length": 2,
            "slow_zlema_length": 3,
        }
        values.update(overrides)
        return DualEmaGoldenCrossBreakthroughConfig(**values)

    def test_source_defaults_construct_explicitly(self):
        config = self.make_config(
            use_trading_session=True,
            trade_session="0400-1500",
            use_trailing_stop=True,
            take_profit_pips=55.0,
            stop_loss_pips=22.0,
            fast_zlema_length=5,
            slow_zlema_length=34,
            warmup_days=4,
        )
        strategy = DualEmaGoldenCrossBreakthrough(config)
        self.assertEqual(strategy.config.trade_session, "0400-1500")
        self.assertEqual(strategy.config.take_profit_pips, 55.0)
        self.assertEqual(strategy.config.stop_loss_pips, 22.0)
        self.assertEqual(strategy.config.fast_zlema_length, 5)
        self.assertEqual(strategy.config.slow_zlema_length, 34)

    def test_zlema_signals_preserve_long_then_short_direction(self):
        strategy = DualEmaGoldenCrossBreakthrough(self.make_config())
        signals = [strategy._advance(price) for price in (5.0, 4.0, 3.0, 2.0, 10.0, 0.0)]
        self.assertIn((True, False), signals)
        self.assertEqual(signals[-1], (False, True))

    def test_trailing_and_fixed_exits_preserve_both_directions(self):
        check = DualEmaGoldenCrossBreakthrough.exit_touched
        self.assertTrue(
            check(
                is_long=True,
                is_short=False,
                entry_price=100.0,
                long_apex=110.0,
                short_apex=None,
                high=110.0,
                low=107.0,
                stop_distance=3.0,
                take_distance=20.0,
                use_trailing_stop=True,
            )
        )
        self.assertFalse(
            check(
                is_long=True,
                is_short=False,
                entry_price=100.0,
                long_apex=110.0,
                short_apex=None,
                high=110.0,
                low=107.0,
                stop_distance=3.0,
                take_distance=20.0,
                use_trailing_stop=False,
            )
        )
        self.assertTrue(
            check(
                is_long=False,
                is_short=True,
                entry_price=100.0,
                long_apex=None,
                short_apex=90.0,
                high=93.0,
                low=90.0,
                stop_distance=3.0,
                take_distance=20.0,
                use_trailing_stop=True,
            )
        )

    def test_session_uses_end_exclusive_utc_minutes(self):
        timestamp = lambda hour: int(
            datetime(2026, 8, 19, hour, tzinfo=timezone.utc).timestamp() * 1_000_000_000
        )
        check = DualEmaGoldenCrossBreakthrough.in_session
        self.assertFalse(check(timestamp(3), 240, 900))
        self.assertTrue(check(timestamp(4), 240, 900))
        self.assertTrue(check(timestamp(14), 240, 900))
        self.assertFalse(check(timestamp(15), 240, 900))

    def test_default_preset_is_loadable_and_internally_consistent(self):
        document = json.loads((PACKAGE_DIR / "configs" / "default.json").read_text())
        strategy_data = document["strategy"]
        config = DualEmaGoldenCrossBreakthroughConfig(
            **{
                **strategy_data,
                "instrument_id": InstrumentId.from_str(strategy_data["instrument_id"]),
                "bar_type": BarType.from_str(strategy_data["bar_type"]),
            },
        )
        DualEmaGoldenCrossBreakthrough(config)
        self.assertLess(config.fast_zlema_length, config.slow_zlema_length)
        market = document["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])

    def test_local_discovery_resolves_package(self):
        descriptor = resolve_strategy(
            "dual_ema_golden_cross_breakthrough_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.config_cls, DualEmaGoldenCrossBreakthroughConfig)
        self.assertIs(descriptor.strategy_cls, DualEmaGoldenCrossBreakthrough)


# --- Strategy Refactor V3 contract -------------------------------------------------


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = getattr(STRATEGY_CLS, SIZING)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    cfg = _preset()["strategy"]
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == json.loads((PACKAGE / "marketplace.json").read_text())["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        kwargs = {"gross": cap}
    elif kind == "reservation":
        kwargs = {"reserved": cap}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False),
              entry_price=None, open_positions=None, session=False):
    calls = []
    positions = [SimpleNamespace(avg_px_open=100.0)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, use_trading_session=session,
                               use_trailing_stop=False, stop_loss_pips=22.0, take_profit_pips=55.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None, _entry_price=entry_price,
        _long_apex=None, _short_apex=None, _session_start=240, _session_end=900,
        _advance=lambda price: signals,
        _has_pending=lambda: pending,
        _price_distance=lambda pips: pips * 0.1,
        exit_touched=STRATEGY_CLS.exit_touched,
        in_session=STRATEGY_CLS.in_session,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_latch_exit", "_is_flat", "_reverse_to", "_position_entry_price",
                 "_update_apexes"):
        setattr(stub, name, MethodType(getattr(STRATEGY_CLS, name), stub))
    return stub, calls, state


def _market_bar(high, low, close, hour=5):
    ts = int(datetime(2026, 8, 19, hour, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    return SimpleNamespace(bar_type=BAR, ts_event=ts,
                           open=SimpleNamespace(as_double=lambda: close),
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signals=(True, False), entry_price=100.0)
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.5))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.5)
    state["positions"] = []
    state["short"] = False
    STRATEGY_CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.5)
    assert stub._deferred_entry is None and stub._entry_price is None


def test_reversal_not_opened_while_opposite_side_open_or_pending():
    stub, calls, _ = _bar_stub(long=True, signals=(False, True), entry_price=100.0)
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 99.5))
    STRATEGY_CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(long=True, signals=(False, True), entry_price=100.0)
    STRATEGY_CLS.on_bar(stub2, _market_bar(101.0, 99.0, 99.5))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    STRATEGY_CLS.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_session_filter_blocks_entries_but_not_exits():
    stub, calls, _ = _bar_stub(signals=(True, False), session=True)
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0, hour=16))
    assert calls == []
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0, hour=5))
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    stub2, calls2, _ = _bar_stub(long=True, entry_price=100.0, session=True)
    STRATEGY_CLS.on_bar(stub2, _market_bar(101.0, 97.8, 98.0, hour=16))
    assert calls2 == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_pip_stop_cancels_and_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True, signals=(False, True), entry_price=100.0)
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 97.8, 98.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_pip_stop_boundaries_for_both_sides():
    stub, calls, _ = _bar_stub(long=True, entry_price=100.0)
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 97.81, 98.0))
    assert calls == []
    stub, calls, _ = _bar_stub(short=True, entry_price=100.0)
    STRATEGY_CLS.on_bar(stub, _market_bar(102.19, 99.0, 101.0))
    assert calls == []
    STRATEGY_CLS.on_bar(stub, _market_bar(102.3, 99.0, 101.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=(True, False))
    stub._exit_pending = True
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DualEmaGoldenCrossBreakthroughConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.001},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pips": 0.05},
    {"take_profit_pips": 0.05},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        STRATEGY_CLS(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = STRATEGY_CLS(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # One HYPE at the benchmark-window median daily close (61.133 USDT) over 100000 x 1.
    assert strategy.config.order_fraction == pytest.approx(61.133 / 100000.0)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pips"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert profile["shorting_required"] is True


if __name__ == "__main__":
    unittest.main()
