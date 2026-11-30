import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_pyramid_linreg_8f328 import PyramidLinreg8f328Config, PyramidLinreg8f328


class PackageTests(unittest.TestCase):

    def test_defaults(self) -> None:
        config = PyramidLinreg8f328Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        PyramidLinreg8f328(config)

    def test_warmup_bars_do_not_raise(self) -> None:
        import unittest.mock as mock
        from nautilus_trader.model.data import Bar
        from nautilus_trader.model.objects import Price, Quantity
        config = PyramidLinreg8f328Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"),
            initial_capital=100000.0,
        )
        s = PyramidLinreg8f328(config)
        inst = type(
            "I",
            (),
            {
                "multiplier": 1.0,
                "min_quantity": 0.001,
                "min_notional": 5.0,
                "make_qty": lambda self, x, round_down=True: x,
            },
        )()
        object.__setattr__(s, "instrument", inst)

        class _P:
            def is_net_long(self, _):
                return False

            def is_net_short(self, _):
                return False

            def is_net_flat(self, _):
                return True

        with mock.patch.object(PyramidLinreg8f328, "portfolio", new_callable=mock.PropertyMock) as pf:
            pf.return_value = _P()
            for i in range(80):
                b = Bar(
                    config.bar_type,
                    Price.from_str("100"),
                    Price.from_str("101"),
                    Price.from_str("99"),
                    Price.from_str("100.5"),
                    Quantity.from_str("1"),
                    i,
                    i,
                )
                s.on_bar(b)



if __name__ == "__main__":
    unittest.main()
