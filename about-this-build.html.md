# About this build

This documentation was built on **2026-12-28 16:32 UTC** from commit 378edc0 on branch main, for **ef 0.1.33** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 378edc034ef3aff59b7f17b5c5d5e4b728258493 |
| Branch              | main                                     |
| Tags at this commit | 0.1.33                                   |
| Working tree        | clean                                    |
| Remote              | https://github.com/addaix/ef             |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | addaix/ef                                                                     |
| Run          | 52337297673                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | 2c6e7fa9a27678b0dd5fe714463c29e4cd6c5a53 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.36  |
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

Latest release: 0.1.33, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/addaix/ef && cd ef
git checkout 378edc034ef3aff59b7f17b5c5d5e4b728258493
pip install "epythet==0.2.36"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
