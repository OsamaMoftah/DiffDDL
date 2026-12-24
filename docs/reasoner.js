// The Python reasoner's arithmetic, for exported rules. tests/test_demo.py checks
// that both give the same answer.
(function (root) {
  const NORMS = ["PERMISSION", "OBLIGATION", "PROHIBITION"];

  function findFacts(text, facts) {
    const clean = text.replace(/\s+/g, " ").trim();
    return new Set(facts.filter((f) => new RegExp(f.pattern, "i").test(clean)).map((f) => f.id));
  }

  function decide(present, rules, off = new Set()) {
    const scores = [0, 0, 0];
    const parts = rules.map((rule, i) => {
      const facts = Object.entries(rule.facts).filter(([id]) => present.has(id));
      const z = facts.reduce((sum, [, w]) => sum + w, rule.bias);
      const contribution = rule.strength / (1 + Math.exp(-z));
      if (!off.has(i)) scores[NORMS.indexOf(rule.norm)] += contribution;
      return { index: i, norm: rule.norm, contribution, facts };
    });
    const winner = present.size && off.size < rules.length ? scores.indexOf(Math.max(...scores)) : -1;
    return { scores, parts, winner };
  }

  root.DiffDDL = { NORMS, findFacts, decide };
})(typeof window === "undefined" ? globalThis : window);
