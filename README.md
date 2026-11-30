# AlgoRover Strategies

Source code of the free strategies in the AlgoRover Marketplace.

## Layout

```text
strategies/
  <strategy>/
    strategy.py                  strategy logic (NautilusTrader)
    configs/default.json         default preset: markets, parameters, backtest settings
    marketplace.json             catalog entry: description, parameters, risk notes, benchmark summary
    exchange_compatibility.json  exchanges the strategy logic was assessed against
    tests/                       unit tests
```

Most directories follow this layout; a few carry extra modules next to `strategy.py`.

## Running the code

The strategies are written for [NautilusTrader](https://github.com/nautechsystems/nautilus_trader)
and import `algorover_backtest_core`, the AlgoRover runtime support package. That package is not
part of this repository, so the code here is published for reading and reference. To run a
strategy, install it from the Marketplace in the AlgoRover app.

## Disclaimer

Nothing in this repository is investment advice. Benchmark figures in `marketplace.json` come from
historical backtests and say nothing about future results. Trading can lose all of the capital you
commit. You are responsible for any use of this code.

## Contributing

This repository is exported from AlgoRover's internal strategy repository, and each export replaces
the contents of `strategies/`. Pull requests cannot be merged here directly; please open an issue
instead.

## License

[MIT](LICENSE)
