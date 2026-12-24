"""The demo page re-implements the reasoner in JavaScript, so check they agree."""

import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import pytest

DOCS = Path(__file__).parent.parent / "docs"
NORMS = ["PERMISSION", "OBLIGATION", "PROHIBITION"]
CLAUSES = {
    "The Distributor shall not sell any product that competes with the Products.": "PROHIBITION",
    "The Licensor may, on ten days\u2019 notice, inspect the Licensee\u2019s books and records.": "PERMISSION",
    "The Buyer shall purchase at least 5,000 units in each calendar year.": "OBLIGATION",
    "Lorem ipsum dolor sit amet.": None,
}


def scores(text, demo):
    present = {
        f["id"] for f in demo["facts"]
        if re.search(f["pattern"], re.sub(r"\s+", " ", text).strip(), re.I | re.ASCII)
    }
    out = [0.0, 0.0, 0.0]
    for rule in demo["rules"]:
        z = rule["bias"] + sum(w for f, w in rule["facts"].items() if f in present)
        out[NORMS.index(rule["norm"])] += rule["strength"] / (1 + math.exp(-z))
    return out, present


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_demo_matches_python():
    script = """
      global.window = {};
      require(process.argv[1] + "/rules.js"); require(process.argv[1] + "/reasoner.js");
      const { findFacts, decide } = window.DiffDDL, d = window.DIFFDDL;
      const texts = JSON.parse(require("fs").readFileSync(0, "utf8"));
      console.log(JSON.stringify(texts.map((t) => decide(findFacts(t, d.facts), d.rules))));
    """
    run = subprocess.run(
        ["node", "-e", script, str(DOCS)], input=json.dumps(list(CLAUSES)),
        capture_output=True, text=True, encoding="utf-8", check=True,
    )
    source = (DOCS / "rules.js").read_text(encoding="utf-8")
    demo = json.loads(source[source.index("{"):].rstrip().rstrip(";"))
    for (text, expected), got in zip(CLAUSES.items(), json.loads(run.stdout)):
        want, present = scores(text, demo)
        assert got["scores"] == pytest.approx(want), text
        assert got["winner"] == (NORMS.index(expected) if expected else -1), text
