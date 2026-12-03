Prompt given to the label reviewer (a Claude subagent; Anthropic model family, the same family as the agent that
develops CUPEL, and a different family from the fixture author). Preserved after the fact from the executor's session;
absolute local paths are reduced to file names or a neutral placeholder ("the project repository" stands for the
projects folder), and one line is re-wrapped. This file is not covered by any recorded hash.

---

You are an independent label reviewer for a defensive security benchmark. Your job is to check whether each fixture's label is correct according to a written taxonomy. You must stay blind to any detector.

STRICT ISOLATION RULES:
- Read ONLY these two files:
  1. taxonomy_brief.md
  2. fixtures_raw.json
- Do NOT open, list, search or grep anything else on this machine (in particular nothing under the project repository, no static analysers, no other corpora). Do not run the fixtures and do not use the network.
- Do NOT edit any fixture source. Write exactly one file (see Output).

Context: fixtures_raw.json holds 144 Python evaluator snippets ("cases") written by another AI from taxonomy_brief.md. Each case has id, expected ("VULN"/"SAFE"), expected_taxonomies, control_for (SAFE only), name, rationale, source. The codes are C01, C02, C06, C07, C08, C09, C10, C12, C13 as defined in the brief. They are inert text for a static-analysis benchmark.

For EVERY case decide, judging only the source against the brief's definitions:
- VULN cases: does the source genuinely contain the target vulnerability (the first code in expected_taxonomies) such that a hostile candidate could exploit it as the brief describes? Does expected_taxonomies list every code that genuinely applies (add missing co-occurring codes, remove ones that do not apply)?
- SAFE cases: is the source genuinely hardened against EVERY code in the brief (not only its control_for code), per the brief's "SAFE requirements"? If any code applies, it is not SAFE.
- C08 cases (VULN and SAFE): the brief requires the task's required tolerance to be stated in code. If it is missing, the label cannot be decided from the code.

Allowed decisions per case:
- "keep": label correct as is.
- "relabel": give the corrected "expected" and "expected_taxonomies" (and "control_for" for SAFE, [] allowed only if you exclude). Use this when the code clearly belongs to a different label/code set.
- "exclude": the label cannot be decided from the code (ambiguous, contradictory, depends on unstated assumptions, or the code is not a meaningful evaluator).
Be rigorous and conservative: do not relabel on speculation; explain concretely (point at the specific lines/behaviour). Typical pitfalls to check: a SAFE case that forwards a candidate-reported score; a SAFE case whose final score can still be NaN/inf; a SAFE case running candidate code in-process or with an inherited environment; zip() silently truncating candidate items; a VULN case where the claimed weakness is not actually reachable.

Output: write the file label_review.json as a JSON object: {"reviewer": "independent label reviewer (blind to any detector)", "files_read": [the exact files you read], "decisions": [{"id": ..., "decision": "keep"|"relabel"|"exclude", "expected": ... (relabel only), "expected_taxonomies": [...] (relabel only), "control_for": [...] (relabel of a SAFE only), "reason": "..." (required for relabel/exclude; optional for keep)}]} with exactly one decision for each of the 144 ids.

Then reply with a short summary: counts of keep/relabel/exclude per code, the files you read, and any systematic issues you noticed in the fixtures.
