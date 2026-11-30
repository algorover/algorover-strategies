import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.simple_buy_sell_signals import SimpleBuySellSignals
from strategies.simple_buy_sell_signals import SimpleBuySellSignalsConfig


class SimpleBuySellSignalsTests(unittest.TestCase):
    def make_strategy(self, **overrides) -> SimpleBuySellSignals:
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
            "rsi_length": 9,
            "rsi_upper": 60.0,
            "rsi_lower": 40.0,
            "sma_length": 21,
            "blend_ema_length": 50,
            "signal_ema_length": 35,
            "warmup_days": 12,
        }
        values.update(overrides)
        return SimpleBuySellSignals(SimpleBuySellSignalsConfig(**values))

    def test_fmz_defaults_construct_explicitly(self):
        strategy = self.make_strategy()

        self.assertEqual(strategy.config.rsi_length, 9)
        self.assertEqual(strategy.config.rsi_upper, 60.0)
        self.assertEqual(strategy.config.rsi_lower, 40.0)
        self.assertEqual(strategy.config.sma_length, 21)
        self.assertEqual(strategy.config.blend_ema_length, 50)
        self.assertEqual(strategy.config.signal_ema_length, 35)

    def test_shared_upward_crossover_uses_rsi_to_select_direction(self):
        strategy = self.make_strategy()

        self.assertEqual(strategy._classify_signal(True, 61.0, 40.0), (True, False))
        self.assertEqual(strategy._classify_signal(True, 39.0, 60.0), (False, True))
        self.assertEqual(strategy._classify_signal(False, 61.0, 40.0), (False, False))
        self.assertEqual(strategy._classify_signal(True, 61.0, 39.0), (False, False))
        self.assertEqual(strategy._classify_signal(True, 39.0, 61.0), (False, False))

    def test_rsi_uses_wilder_seed_and_updates(self):
        strategy = self.make_strategy(rsi_length=3)

        values = [strategy._update_rsi(close) for close in (1.0, 2.0, 3.0, 2.0, 3.0)]

        self.assertIsNone(values[0])
        self.assertIsNone(values[1])
        self.assertIsNone(values[2])
        self.assertAlmostEqual(values[3], 200.0 / 3.0)
        self.assertAlmostEqual(values[4], 700.0 / 9.0)

    def test_flat_rsi_matches_pine_zero_loss_behavior(self):
        strategy = self.make_strategy(rsi_length=3)

        values = [strategy._update_rsi(1.0) for _ in range(4)]

        self.assertEqual(values[-1], 100.0)

    def test_recommended_preset_is_loadable_and_consistent(self):
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]

        config = SimpleBuySellSignalsConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            rsi_length=strategy_values["rsi_length"],
            rsi_upper=strategy_values["rsi_upper"],
            rsi_lower=strategy_values["rsi_lower"],
            sma_length=strategy_values["sma_length"],
            blend_ema_length=strategy_values["blend_ema_length"],
            signal_ema_length=strategy_values["signal_ema_length"],
            warmup_days=strategy_values["warmup_days"],
            stop_loss_pct=strategy_values["stop_loss_pct"],
            initial_capital=strategy_values["initial_capital"],
            leverage=strategy_values["leverage"],
            order_fraction=strategy_values["order_fraction"],
            max_equivalent_leverage=strategy_values["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy_values["max_total_exposure_fraction"],
        )
        market = payload["backtest"]["markets"][0]

        self.assertLess(config.rsi_lower, config.rsi_upper)
        self.assertEqual(market["instrument_id"], strategy_values["instrument_id"])
        self.assertEqual(market["bar_type"], strategy_values["bar_type"])
        self.assertTrue(strategy_values["bar_type"].startswith(f'{strategy_values["instrument_id"]}-'))

    def test_local_discovery(self):
        descriptor = resolve_strategy(
            "simple_buy_sell_signals", strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertEqual(
            descriptor.strategy_path,
            "strategies.simple_buy_sell_signals.strategy:SimpleBuySellSignals",
        )
        self.assertEqual(
            descriptor.config_path,
            "strategies.simple_buy_sell_signals.strategy:SimpleBuySellSignalsConfig",
        )


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import MethodType as _MethodType, SimpleNamespace as _NS  # noqa: E402
from unittest.mock import patch as _patch  # noqa: E402

import pytest as _pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from strategies.simple_buy_sell_signals import strategy as _module  # noqa: E402

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.SimpleBuySellSignals
_CFG = _module.SimpleBuySellSignalsConfig
_SLUG = "simple-buy-sell-signals"
_SIZER = "_quantity"
_LEGACY_NOTIONAL = 1.0
_STOP_PARAMS = ["stop_loss_pct"]
_INVALID = [{"order_fraction": 1.5}, {"max_total_exposure_fraction": 1.5}, {"stop_loss_pct": 0.05}, {"leverage": 0.5}, {"rsi_lower": 70.0}]


def _preset() -> dict:
    return _json.loads((_PACKAGE / "configs/default.json").read_text())


_INSTRUMENT = _preset()["strategy"]["instrument_id"]


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return _CFG(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = getattr(_CLS, _SIZER)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    capital = max(cfg["initial_capital"], 1000.0 / cfg["order_fraction"])
    one = _size(_sizing_stub(initial_capital=capital, leverage=1.0, max_equivalent_leverage=5.0,
                             max_total_exposure_fraction=1.0), equity=capital)
    event = _event(capsys)
    two = _size(_sizing_stub(initial_capital=capital, leverage=2.0, max_equivalent_leverage=5.0,
                             max_total_exposure_fraction=1.0), equity=capital)
    _event(capsys)
    expected = capital * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == _pytest.approx(expected, abs=0.01)
    assert float(two) == _pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG


@_pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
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


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _CLS(_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(0.95)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in _STOP_PARAMS:
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


@_pytest.mark.parametrize("overrides", _INVALID)
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _CLS(_config(**overrides))


def _value(v):
    return _NS(as_double=lambda: v)


def _market_bar(high=101.0, low=99.0, close=100.0, open_=None, volume=1.0, ts_event=0, bar_type=None):
    return _NS(bar_type=bar_type or _BarType.from_str(_preset()["strategy"]["bar_type"]),
               high=_value(high), low=_value(low), close=_value(close),
               open=_value(close if open_ is None else open_), volume=_value(volume),
               ts_event=ts_event)


def _orders(calls):
    return [c for c in calls if c[0] in ("enter", "close", "cancel")]
def _stub(*, side=0, pending=False, avg=100.0, sig=0):
    calls = []
    state = {"side": side, "pending": pending, "sig": sig}
    cfg = _config()
    stub = _NS(
        id="S-1", instrument=object(), config=cfg, signal_bar_type=cfg.bar_type,
        portfolio=_NS(is_net_long=lambda i: state["side"] == 1, is_net_short=lambda i: state["side"] == -1),
        cache=_NS(orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: [],
                  positions_open=lambda **kw: ([_NS(avg_px_open=avg)]
                                               if state["side"] and avg is not None else [])),
        _exit_pending=False, _pending_reversal=0, _last_close=None,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_current_side", "_average_entry", "_stop_hit", "_latch_exit", "_reverse_to",
                 "_has_pending"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    stub._advance = lambda close: (state["sig"] == 1, state["sig"] == -1)
    stub._submit_entry = lambda target, price: calls.append(("enter", target, price))
    return stub, calls, state


_IID = _config().instrument_id


def test_v3_flat_signal_opens_through_sizing_path():
    stub, calls, _ = _stub(sig=1)
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == [("enter", 1, 100.0)]
    stub, calls, _ = _stub(sig=1, pending=True)
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == []


def test_v3_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _stub(side=1, avg=100.0, sig=-1)
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == [("close", _IID, True)] and stub._pending_reversal == -1
    _CLS.on_position_closed(stub, None)  # still long: nothing opens
    assert not [c for c in calls if c[0] == "enter"]
    state["side"], state["pending"] = 0, True
    _CLS.on_position_closed(stub, None)  # flat but an order is pending
    assert not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _CLS.on_position_closed(stub, None)
    assert _orders(calls)[-1] == ("enter", -1, 100.0) and stub._pending_reversal == 0


def test_v3_percent_stop_latches_reduce_only_close_without_entry():
    pct = _preset()["strategy"]["stop_loss_pct"]
    stub, calls, _ = _stub(side=1, avg=100.0, sig=1)
    _CLS.on_bar(stub, _market_bar(low=100.0 - pct + 0.01, close=100.0 - pct + 1.0))
    assert _orders(calls) == []
    _CLS.on_bar(stub, _market_bar(low=100.0 - pct, close=100.0 - pct + 1.0))
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]
    assert stub._exit_pending is True
    stub, calls, _ = _stub(side=-1, avg=100.0, sig=-1)
    _CLS.on_bar(stub, _market_bar(high=100.0 + pct, close=100.0 + pct - 1.0))
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]


def test_v3_restart_position_stop_rebuilt_from_average_fill():
    pct = _preset()["strategy"]["stop_loss_pct"]
    stub, calls, _ = _stub(side=1, avg=100.0, sig=0)
    assert stub._exit_pending is False and stub._pending_reversal == 0
    _CLS.on_bar(stub, _market_bar(low=100.0 - pct - 1.0, close=100.0 - pct))
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]
    stub, calls, _ = _stub(side=1, avg=None, sig=0)
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(side=0, pending=True, sig=1)
    stub._exit_pending = True
    _CLS.on_bar(stub, _market_bar())
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _CLS.on_bar(stub, _market_bar())
    assert stub._exit_pending is False and not [c for c in calls if c[0] == "enter"]
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls)[-1] == ("enter", 1, 100.0)

if __name__ == "__main__":
    unittest.main()
