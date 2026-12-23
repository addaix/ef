# About this build

This documentation was built on **2026-12-23 18:19 UTC** from commit 85b90a2 on branch main, for **ef 0.1.30** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.1.30) is behind the latest release on PyPI (0.1.31): `pip install ef` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 85b90a205339cb8412b57d82556a6ecba5d9a9c3 |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/addaix/ef             |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | addaix/ef                                                                     |
| Run          | 51404736542                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | 85b90a205339cb8412b57d82556a6ecba5d9a9c3 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.32  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                                         |
|---------------|-----------------------------------------|
| theme         | auto (Sphinx theme sphinxawesome_theme) |
| accent        | #783b83                                 |
| api_generator | autosummary                             |
| ignore        | tests/, scrap/, examples/               |
| agent_outputs | true                                    |
| aggregates    | md                                      |
| ai_artifacts  | true                                    |

## Package on PyPI

Latest release: 0.1.31, newer than the documented version (0.1.30).

## Reproduce

```bash
git clone https://github.com/addaix/ef && cd ef
git checkout 85b90a205339cb8412b57d82556a6ecba5d9a9c3
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
