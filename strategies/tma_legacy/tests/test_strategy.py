import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.tma_legacy import TmaLegacyStrategy, TmaLegacyStrategyConfig
from strategies.tma_legacy.strategy import _hidden_divergence, _is_pivot


class TmaLegacyStrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = TmaLegacyStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL",
            ),
            rsi_normal_length=14,
            rsi_smoothed_length=40,
            rsi_smoothed_ma_length=40,
            rsi_momentum_length=5,
            smooth_rsi_ma_length=34,
            adx_smoothing=14,
            di_length=14,
            adx_threshold=15,
            stochastic_k=5,
            momentum_length=5,
            stochastic_rsi_length=5,
            stochastic_length=34,
            momentum_smma_length=25,
            pivot_right=5,
            pivot_left=5,
            range_upper=60,
            range_lower=5,
        )
        strategy = TmaLegacyStrategy(config)
        self.assertEqual(strategy.config.rsi_mode, "RSI Divergence")
        self.assertEqual(strategy.config.pivot_right, 5)
        self.assertEqual(strategy.config.range_upper, 60)

    def test_pivot_helper_uses_source_right_offset_candidate(self):
        values = [50.0, 45.0, 40.0, 30.0, 35.0, 42.0, 44.0]
        self.assertTrue(_is_pivot(values, left=3, right=3, find_low=True))
        self.assertFalse(_is_pivot(values, left=3, right=3, find_low=False))

    def test_hidden_bullish_direction_matches_source(self):
        self.assertTrue(
            _hidden_divergence(
                previous=(0, 40.0, 100.0),
                current_index=10,
                oscillator=30.0,
                price=105.0,
                range_lower=5,
                range_upper=60,
                bullish=True,
            ),
        )

    def test_hidden_bearish_direction_matches_source(self):
        self.assertTrue(
            _hidden_divergence(
                previous=(0, 60.0, 110.0),
                current_index=10,
                oscillator=70.0,
                price=105.0,
                range_lower=5,
                range_upper=60,
                bullish=False,
            ),
        )

    def test_shifted_pivot_range_matches_source(self):
        self.assertFalse(
            _hidden_divergence(
                previous=(0, 40.0, 100.0),
                current_index=5,
                oscillator=30.0,
                price=105.0,
                range_lower=5,
                range_upper=60,
                bullish=True,
            ),
        )
        self.assertTrue(
            _hidden_divergence(
                previous=(0, 40.0, 100.0),
                current_index=6,
                oscillator=30.0,
                price=105.0,
                range_lower=5,
                range_upper=60,
                bullish=True,
            ),
        )

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = TmaLegacyStrategyConfig(
            **{
                **strategy_data,
                "instrument_id": InstrumentId.from_str(strategy_data["instrument_id"]),
                "bar_type": BarType.from_str(strategy_data["bar_type"]),
            },
        )
        TmaLegacyStrategy(config)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertFalse(payload["backtest"]["download"])

    def test_package_exports_exactly_one_config_and_strategy(self):
        import strategies.tma_legacy as package

        exported = [getattr(package, name) for name in package.__all__]
        concrete_configs = [
            value
            for value in exported
            if isinstance(value, type)
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for value in exported
            if isinstance(value, type)
            and issubclass(value, Strategy)
            and value is not Strategy
        ]
        self.assertEqual(concrete_configs, [TmaLegacyStrategyConfig])
        self.assertEqual(concrete_strategies, [TmaLegacyStrategy])
        self.assertEqual(package.__all__, ["TmaLegacyStrategy", "TmaLegacyStrategyConfig"])

    def test_local_discovery_resolves_strategy(self):
        resolved = resolve_strategy(
            "tma_legacy", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(resolved.strategy_cls, TmaLegacyStrategy)
        self.assertIs(resolved.config_cls, TmaLegacyStrategyConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest
from nautilus_trader.model.enums import OrderSide as _Side

from strategies.tma_legacy import strategy as _module
from strategies.tma_legacy.strategy import TmaLegacyStrategy as _Strategy
from strategies.tma_legacy.strategy import TmaLegacyStrategyConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_INSTR = "X-PERP.BINANCE"


def _v3_preset(name: str = "default") -> dict:
    return _json.loads((_PACKAGE / f"configs/{name}.json").read_text())


def _v3_config(**overrides):
    from nautilus_trader.model.data import BarType
    from nautilus_trader.model.identifiers import InstrumentId

    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    stub = _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )
    return stub


_PRICE = 100.0


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, _PRICE)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=_PRICE)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=50.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=50.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (_PRICE * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "tma-legacy"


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
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _Strategy(_v3_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant["venues"].values():
            assert strategy.config.leverage == venue["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    # Source sizing mapping.
    assert strategy.config.leverage == 1.0
    # 1 ETH x median ETHUSDT close 1860.57 (2026-05-22..2026-08-20) / 10000.
    assert strategy.config.order_fraction == pytest.approx(1860.57 / 10000.0)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- exits, latch, restart and reversal behaviour --------------------------------


def _mbar(high=101.0, low=99.0, close=100.0, open_=None, volume=1.0, ts=10**18):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close),
               open=f(close if open_ is None else open_), volume=f(volume), ts_event=ts)


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, methods=(), cfg=None,
          **extra):
    calls = []
    live = {"long": long, "short": short, "pending": pending,
            "positions": [_NS(avg_px_open=avg, is_long=long, is_short=short, id="P-1",
                              quantity=_NS(as_double=lambda: 1.0))] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, **(cfg or {})})
    cfg.instrument_id = _INSTR
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=object(), config=cfg,
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"],
                      net_position=lambda i: 1.0 if live["long"] else (-1.0 if live["short"] else 0.0)),
        cache=_NS(positions_open=lambda **kw: live["positions"],
                  orders_open=lambda **kw: [1] if live["pending"] else [],
                  orders_inflight=lambda **kw: []),
        _exit_pending=False, _deferred_entry=None,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda *a, **k: (calls.append(("enter", next((x for x in a if isinstance(x, _Side)), _Side.BUY))), True)[1],
    )
    for key, value in extra.items():
        setattr(stub, key, value)
    for name in ("_has_pending", "_latch_exit", "_is_flat", "_fill_price", "_loss_hit", "_stage",
                 "on_position_closed", *methods):
        if hasattr(_Strategy, name) and name not in extra:
            setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _closed():
    return _NS(instrument_id=_INSTR)


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


_LONG, _SHORT, _NONE = (True, False), (False, True), None


def _s(signal=_NONE, **kw):
    stub, calls, live = _stub(cfg={"bar_type": "BT"}, **kw)
    stub._advance = lambda *a, **k: stub.signal
    stub.signal = signal
    return stub, calls, live


def _sbar():
    return _mbar(high=100.1, low=99.9, close=100.0)


def test_flat_signal_enters():
    stub, calls, _ = _s(signal=_LONG)
    _Strategy.on_bar(stub, _sbar())
    assert calls == [("enter", _Side.BUY)]


def test_short_signal_when_flat_enters_short():
    stub, calls, _ = _s(signal=_SHORT)
    _Strategy.on_bar(stub, _sbar())
    assert calls == [("enter", _Side.SELL)]


def test_same_side_signal_does_not_add():
    stub, calls, _ = _s(signal=_LONG, long=True)
    _Strategy.on_bar(stub, _sbar())
    assert not _entries(calls)


def test_pending_order_blocks_entry():
    stub, calls, _ = _s(signal=_LONG, pending=True)
    _Strategy.on_bar(stub, _sbar())
    assert not _entries(calls)


def test_long_stop_from_actual_fill_latches_reduce_only_close():
    pct = _v3_preset()["strategy"]["stop_loss_pct"]
    edge = 100.0 * (100.0 - pct) / 100.0
    stub, calls, live = _s(long=True)
    _Strategy.on_bar(stub, _mbar(high=100.1, low=edge + 0.01, close=100.0))
    assert not [c for c in calls if c[0] in ("cancel", "close")]
    stub.signal = _LONG
    _Strategy.on_bar(stub, _mbar(high=100.1, low=edge, close=100.0))
    assert calls[-2:] == [("cancel",), ("close", True)] and stub._exit_pending
    assert not _entries(calls)
    _flat(live)
    live["pending"] = True
    _Strategy.on_bar(stub, _sbar())
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    _Strategy.on_bar(stub, _sbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_stop_at_exact_boundary():
    pct = _v3_preset()["strategy"]["stop_loss_pct"]
    edge = 100.0 * (100.0 + pct) / 100.0
    stub, calls, _ = _s(short=True)
    _Strategy.on_bar(stub, _mbar(high=edge - 0.01, low=99.9, close=100.0))
    assert not [c for c in calls if c[0] in ("cancel", "close")]
    _Strategy.on_bar(stub, _mbar(high=edge, low=99.9, close=100.0))
    assert calls[-2:] == [("cancel",), ("close", True)]


def test_restart_rebuilds_stop_from_avg_px_open():
    pct = _v3_preset()["strategy"]["stop_loss_pct"]
    edge = 200.0 * (100.0 - pct) / 100.0
    stub, calls, _ = _s(long=True, avg=200.0)
    _Strategy.on_bar(stub, _mbar(high=200.1, low=edge + 0.01, close=200.0))
    assert not [c for c in calls if c[0] in ("cancel", "close")]
    _Strategy.on_bar(stub, _mbar(high=200.1, low=edge, close=200.0))
    assert calls[-2:] == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _s(long=True, record=False)
    _Strategy.on_bar(stub, _sbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live = _s(signal=_LONG, short=True)
    _Strategy.on_bar(stub, _sbar())
    assert calls == [("close", True)]
    assert stub._deferred_entry[0] == _Side.BUY
    _Strategy.on_position_closed(stub, _closed())  # still short in cache -> no entry
    assert not _entries(calls)
    stub._deferred_entry = (_Side.BUY, 100.0)
    _flat(live)
    live["pending"] = True
    _Strategy.on_position_closed(stub, _closed())  # flat but an order is pending -> no entry
    assert not _entries(calls)
    live["pending"] = False
    stub._deferred_entry = (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, _closed())
    assert calls[-1] == ("enter", _Side.BUY)


if __name__ == "__main__":
    unittest.main()
