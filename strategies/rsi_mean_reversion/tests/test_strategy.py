import json
from pathlib import Path
import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.discovery import instantiate_config_class, resolve_strategy
from strategies.rsi_mean_reversion import RsiMeanReversion, RsiMeanReversionConfig
from strategies.rsi_mean_reversion.strategy import _signal_values


PACKAGE = Path(__file__).resolve().parents[1]


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 1.00:.2f}"),
        low=Price.from_str(f"{close - 1.00:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = RsiMeanReversionConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"
            ),
            frequency=10,
            rsi_frequency=40,
            buy_zone_distance=5.0,
            avg_down_atr_period=20,
            avg_down_atr_sum=3,
            use_absolute_rsi_barrier=True,
            max_entries=3,
            stop_loss_pct=20.0,
        )
        strategy = RsiMeanReversion(config)
        self.assertEqual(strategy.config.frequency, 10)
        self.assertEqual(strategy.config.rsi_frequency, 40)
        self.assertEqual(strategy.config.max_entries, 3)

    def test_source_signal_direction_and_barrier(self):
        self.assertEqual(
            _signal_values(44.0, 50.0, 5.0, True),
            {"buy": True, "close": False},
        )
        self.assertEqual(
            _signal_values(52.0, 50.0, 5.0, True),
            {"buy": False, "close": True},
        )
        self.assertEqual(
            _signal_values(49.0, 48.0, 5.0, True),
            {"buy": False, "close": False},
        )
        self.assertTrue(_signal_values(49.0, 48.0, 5.0, False)["close"])

    def test_atr_uses_wilder_smoothing_and_rolling_sum(self):
        config = RsiMeanReversionConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"
            ),
            avg_down_atr_period=2,
            avg_down_atr_sum=3,
        )
        strategy = RsiMeanReversion(config)
        strategy._update_atr(11.0, 9.0, 10.0)
        strategy._update_atr(13.0, 10.0, 12.0)
        strategy._update_atr(14.0, 12.0, 13.0)
        strategy._update_atr(17.0, 13.0, 16.0)
        self.assertEqual(list(strategy._atr_values), [2.5, 2.25, 3.125])

    def test_default_preset_is_loadable_and_consistent(self):
        preset = json.loads((PACKAGE / "configs" / "default.json").read_text())
        marketplace = json.loads((PACKAGE / "marketplace.json").read_text())
        values = preset["strategy"]
        descriptor = resolve_strategy("rsi_mean_reversion", strategies_root=PACKAGE.parent)
        config = instantiate_config_class(descriptor.config_cls, values)
        self.assertIsInstance(config, RsiMeanReversionConfig)
        self.assertTrue(marketplace["version"])
        self.assertEqual(marketplace["slug"], "rsi-mean-reversion")
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreaterEqual(config.warmup_days, 50)
        self.assertEqual(
            preset["backtest"]["markets"][0]["instrument_id"],
            str(config.instrument_id),
        )

    def test_discovery_exposes_exact_strategy_classes(self):
        descriptor = resolve_strategy("rsi_mean_reversion", strategies_root=PACKAGE.parent)
        self.assertIs(descriptor.strategy_cls, RsiMeanReversion)
        self.assertIs(descriptor.config_cls, RsiMeanReversionConfig)

    def test_indicator_warmup_accepts_daily_bars(self):
        config = RsiMeanReversionConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"
            ),
        )
        strategy = RsiMeanReversion(config)
        result = None
        for index in range(60):
            close = 100.0 + (index % 7) - index * 0.05
            result = strategy._advance(_bar(close, index + 1), trade=True)
        self.assertIsNotNone(result)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import MethodType as _MethodType, SimpleNamespace as _NS  # noqa: E402
from unittest.mock import patch as _patch  # noqa: E402

import pytest as _pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide as _Side  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from strategies.rsi_mean_reversion import strategy as _module  # noqa: E402

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.RsiMeanReversion
_CFG = _module.RsiMeanReversionConfig
_SLUG = "rsi-mean-reversion"
_SIZER = "_quantity"
_LEGACY_NOTIONAL = 0.999999999
_STOP_PARAMS = ['stop_loss_pct']
_INVALID = [{'order_fraction': 0.5}, {'max_total_exposure_fraction': 1.5}, {'leverage': 0.5}, {'stop_loss_pct': 0.05}, {'stop_loss_pct': 100.0}, {'max_entries': 4}]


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
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(0.999999999)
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


_STOP_PCT = 20.0


def test_v3_last_allowed_leg_succeeds_and_next_leg_rejected(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    cfg = stub.config
    leg = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    legs = cfg.max_entries
    assert _size(stub, gross=(legs - 1) * leg) is not None
    assert _event(capsys)["event"] == "order_sizing.approved"
    assert _size(stub, gross=legs * leg) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def _stub(*, long=False, pending=False, avg_px_open=100.0, record=True, buy=False, close_sig=False,
          entry_count=0, average=0.0, atr=(1.0, 1.0, 1.0)):
    calls = []
    state = {"long": long, "pending": pending,
             "positions": [_NS(avg_px_open=avg_px_open)] if long and record else []}
    bar_type = _market_bar().bar_type
    cfg = _config()
    stub = _NS(
        id="S-1", instrument=object(), signal_bar_type=bar_type,
        config=_NS(**{**{k: getattr(cfg, k) for k in cfg.__struct_fields__},
                      "instrument_id": _INSTRUMENT, "bar_type": bar_type}),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: False),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        _exit_pending=False, _entry_count=entry_count, _entry_quantity=1.0 if entry_count else 0.0,
        _average_entry_price=average, _atr_values=list(atr),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_stop_hit", "_latch_exit", "_risk_exit", "_has_pending", "_reset_entries"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    stub._advance = lambda bar, trade: {"buy": buy, "close": close_sig}
    stub._enter = lambda price: calls.append(("enter", _Side.BUY, price))
    return stub, calls, state


def test_v3_first_leg_from_flat_and_adds_bounded_by_max_entries():
    stub, calls, _ = _stub(buy=True)
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == [("enter", _Side.BUY, 100.0)]
    # add-on only below average - atr_sum x count, and never beyond max_entries
    stub, calls, _ = _stub(long=True, buy=True, entry_count=1, average=110.0)
    _CLS.on_bar(stub, _market_bar(low=99.5))
    assert _orders(calls) == [("enter", _Side.BUY, 100.0)]
    stub, calls, _ = _stub(long=True, buy=True, entry_count=3, average=200.0)
    _CLS.on_bar(stub, _market_bar(low=99.5))
    assert _orders(calls) == []
    stub, calls, _ = _stub(pending=True, buy=True)
    _CLS.on_bar(stub, _market_bar())
    assert calls == []


def test_v3_soft_close_is_reduce_only():
    stub, calls, _ = _stub(long=True, close_sig=True, entry_count=1, average=100.0)
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == [("close", _INSTRUMENT, True)]


def test_v3_stop_uses_actual_average_entry_boundary():
    edge = 100.0 * (100.0 - _STOP_PCT) / 100.0
    stub, calls, _ = _stub(long=True, entry_count=1, average=100.0)
    _CLS.on_bar(stub, _market_bar(low=edge + 0.01))
    assert _orders(calls) == []
    _CLS.on_bar(stub, _market_bar(low=edge))
    assert _orders(calls) == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_v3_restart_stop_rebuilt_from_average_entry_or_closed():
    stub, calls, _ = _stub(long=True, avg_px_open=200.0, buy=True)
    _CLS.on_bar(stub, _market_bar(high=201.0, low=200.0 * (100.0 - _STOP_PCT) / 100.0 + 0.5, close=170.0))
    assert _orders(calls) == []  # no leg count after restart -> no add-on, stop rebuilt from avg
    _CLS.on_bar(stub, _market_bar(high=201.0, low=200.0 * (100.0 - _STOP_PCT) / 100.0, close=160.0))
    assert _orders(calls) == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    stub2, calls2, _ = _stub(long=True, record=False)
    _CLS.on_bar(stub2, _market_bar())
    assert _orders(calls2) == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub2._exit_pending is True


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(pending=True, buy=True)
    stub._exit_pending = True
    _CLS.on_bar(stub, _market_bar())
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _CLS.on_bar(stub, _market_bar())
    assert stub._exit_pending is False
    assert _orders(calls)[-1] == ("enter", _Side.BUY, 100.0)


if __name__ == "__main__":
    unittest.main()
