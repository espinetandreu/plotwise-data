# Contributing to plotwise-data

Thank you for your interest in contributing!

## How to contribute

1. Fork this repository
2. Create a feature branch
3. Make your changes
4. Run tests: `pip install -e ".[sdmx]" pytest && pytest tests/ -v`
5. Submit a pull request

## Development setup

```bash
git clone https://github.com/<your-username>/plotwise-data.git
cd plotwise-data
pip install -e ".[sdmx]"
pip install pytest pytest-asyncio
pytest tests/ -v
```

## Note on repository structure

This repository is a read-only mirror of the `packages/plotwise-data/` directory
in our development monorepo. Your PR will be reviewed here and synced upstream.

## Code of Conduct

Be respectful and constructive. We're all here to build great software.
