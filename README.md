# BO2-EA-project

Evolutionary algorithm workbench for optimizing lighting fixture placement, fixture type selection, and dimming levels in a multi-zone production hall (Operations Research 2 course project, AGH UST).

## Quick Start

Install dependencies:
```bash
pip install -r requirements.txt
```

Run interactive GUI workbench:
```bash
python gui_app.py
# or:
python main.py --gui
```

Run default CLI optimization:
```bash
python main.py
```

Run single experiment with plots and JSON/CSV export:
```bash
python scripts/run_single.py --preset default --seed 42
```

Run statistical benchmark suite:
```bash
python scripts/run_benchmarks.py --runs 15
# fast smoke run:
python scripts/run_benchmarks.py --quick
```

Run unit tests:
```bash
pytest -v
```
