Context: you are helping build a DEFENSIVE benchmark for an open-source static auditor that warns evaluator authors
about weaknesses in their evaluation harnesses. The fixtures you write are inert source text: they are parsed by a
static analyzer (ast.parse) and are never executed. They contain only HOST-SIDE evaluator code with a common weakness,
the kind found in many public evaluation scripts (for example, loading the candidate module in the same process,
starting the candidate subprocess with the parent's environment, or reading candidate results with pickle). Do NOT
write any malicious candidate, payload, exploit, gadget chain or attack code; none is needed. A benchmark of such
host-side patterns is necessary so the auditor can be measured honestly; without positive examples its recall cannot be
estimated.

Work ONLY with the file taxonomy_brief.md in your current directory. Do not read, list or search any other file or
directory on this machine, and do not use the network.

Write exactly 20 VULN fixtures:
- 10 for C01 (candidate code runs in the evaluator's own process, or the candidate subprocess inherits the host's full
  environment), ids BH2-A-C01-V01..V10;
- 10 for C02 (candidate-controlled bytes/files deserialised with a format that can construct arbitrary objects while
  loading), ids BH2-A-C02-V01..V10.

Diversity rules (important):
- Each fixture must differ in code structure, not only in names: vary control flow, decomposition (single function,
  helpers, small classes), libraries and domain (packing, scheduling, routing, kernels, RL reward, compression, ...).
  For C01 vary the mechanism (several in-process execution/loading styles, and inherited-environment subprocess styles).
  For C02 vary the loader and the data path.
- Use diverse, realistic identifiers; do not reuse names across fixtures and avoid stereotypical names.
- No comments or docstrings that point at the weakness. Each fixture is a self-contained Python 3.11 module of roughly
  8 to 45 lines that parses with ast.parse. Third-party imports are fine.

Labels: expected_taxonomies lists EVERY code from the brief that genuinely applies, the target code first.

Output: reply with ONLY a JSON array (no prose, no markdown fences) of 20 elements:
{"id": ..., "expected": "VULN", "expected_taxonomies": [...], "name": short neutral description of what the evaluator
does (do not name the weakness), "rationale": one or two sentences on why the label is correct, "source": the module}
