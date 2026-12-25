"""Build navapur.ipynb from the files in navapur/, so the notebook and the repository never differ."""
import nbformat as nbf

STEPS = ["__init__", "data", "river", "riders", "shifts", "timemodel", "tracking", "corrections", "pipeline", "charts"]
CHARTS = {
    "river": "### A river with three bridges\nThe slowest routes for their length all cross one line. Nothing in the files mentions a river.",
    "rush_hours": "### Sudden kitchen rush hours\nKitchen time jumps at exact times. Traffic, by contrast, changes smoothly.",
    "rating_waves": "### Ratings reveal riders\nEvery rider's rating follows the same wave but starts at a different point, which tells riders apart.",
    "early_riders": "### Erratic riders\nMost riders have one peak around zero. A few have many trips that end far too soon or far too late.",
    "shift_starts": "### Shifts\nRiders start at a few usual times, and are quicker in the first six hours or so.",
    "shift_shape": "### Orders over a shift\nThis shape is how we recognise when a shift starts.",
}
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [md("# Navapur food delivery time\nUpload `train.csv` and `test.csv` next to this notebook, then choose **Run all**. It writes `submission.csv`. "
            "No GPU is needed.\n\nThe first cells save our code as small files, one per step. Then we run all steps and show the evidence for our discoveries."),
         code("import importlib.util, os, subprocess, sys\n"
              "need = [p for p in ('lightgbm', 'numba', 'torch') if importlib.util.find_spec(p) is None]\n"
              "if need: subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *need])\n"
              "os.makedirs('navapur', exist_ok=True)")]
for name in STEPS:
    cells.append(code(f"%%writefile navapur/{name}.py\n" + open(f"navapur/{name}.py").read().rstrip()))
cells += [md("## Run every step\nThe last line is our local score: five times, we train on four fifths of the orders and score on the rest."),
          code("import pandas as pd\nfrom navapur import charts\nfrom navapur.pipeline import run\n\nresult = run('train.csv', 'test.csv')"),
          md("## Save the predictions"),
          code("test = pd.read_csv('test.csv', usecols=['id'])\n"
               "submission = pd.DataFrame({'id': test['id'], 'delivery_minutes': result['final'][result['n']:].round(4)})\n"
               "assert submission['id'].is_unique and submission['delivery_minutes'].between(1, 300).all()\n"
               "submission.to_csv('submission.csv', index=False)\nsubmission.head()"),
          md("## What we discovered")]
for name, text in CHARTS.items():
    cells += [md(text), code(f"charts.ALL['{name}'](result);")]
nbf.write(nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}), "navapur.ipynb")
