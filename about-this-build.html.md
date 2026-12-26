# About this build

This documentation was built on **2026-12-26 03:42 UTC** from commit 60312e0 on branch main, for **ef 0.1.31** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.1.31) is behind the latest release on PyPI (0.1.32): `pip install ef` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 60312e0bc7e4cb7c7544f34e59ef2557d9173079 |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/addaix/ef             |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | addaix/ef                                                                     |
| Run          | 51891752991                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | 60312e0bc7e4cb7c7544f34e59ef2557d9173079 (in the history of the built commit) |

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

Latest release: 0.1.32, newer than the documented version (0.1.31).

## Reproduce

```bash
git clone https://github.com/addaix/ef && cd ef
git checkout 60312e0bc7e4cb7c7544f34e59ef2557d9173079
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
