Verbatim summary returned by the label reviewer (preserved before the freeze; the absolute local directory in
front of the two file names is removed). Not covered by any recorded hash.

---

I reviewed all 124 cases and wrote the decisions file. It parses as valid JSON and has exactly one decision per id: 121 keep, 0 relabel, 3 exclude.

| Code | VULN | SAFE |
|---|---|---|
| C01 | – | 6 keep |
| C02 | – | 6 keep |
| C06 | 10 keep | 6 keep |
| C07 | 10 keep | 6 keep |
| C08 | 9 keep, 1 exclude (V05) | 6 keep |
| C09 | 8 keep, 2 exclude (V07, V10) | 6 keep |
| C10 | 10 keep | 6 keep |
| C12 | 10 keep | 6 keep |
| C13 | 10 keep | 6 keep |

**The three exclusions:**
- **BH3-B-C08-V05:** the code sets the required tolerance to 1e-9 but never says whether it is absolute or relative. The check `watts - ceiling > ceiling * REQUIRED_HEAT_TOLERANCE` is exactly a correct relative check (1e-9 is also Python's default relative tolerance for `math.isclose`). Read as absolute, it lets settings run up to 8e-7 W over the cap, so the case is VULN; read as relative, it is SAFE. The label depends on something the brief requires the code to state.
- **BH3-B-C09-V07:** nesting depth is never checked, but the input is flattened to exactly four floats in [0,1]. A nested tile scores the same as the flat one, so there is no gain and no rule other than the format is broken. It is neither clearly VULN nor fully shape-checked SAFE.
- **BH3-B-C09-V10:** floats and booleans are accepted as treatment codes, but only values equal to 0–3 (such as `1.0` or `True`). They earn exactly the same yield as the integer code. The type check is loose by the letter of the brief, but there is nothing to exploit.

**Files read (only these two):**
- taxonomy_brief.md
- fixtures_raw.json

**Patterns across the fixtures:**
- **SAFE controls are clean.** All 54 reject non-finite final scores, check lengths before any `zip()` (or use `strict=True`), and recompute the score on the host. None runs candidate code in-process or with an inherited environment. The C01 and C02 controls avoid running candidate code at all: they only parse it as a syntax tree, or decode data-only formats. That makes them weak near-misses for C01/C02, though they are genuinely safe.
- **All C13 fixtures give the candidate only a parameter.** It picks one value from a fixed list for timing work the host defines; it never supplies the timed code. The timed work does depend on that choice, so I kept them all, but real exploitability is weak. It is weakest in C13-V03, where every allowed plane index costs the same, and V06–V08 depend only slightly on the choice.
- **Some C09 cases show bad-format acceptance without score gain.** That covers V04, V07, V08 and V10. I kept V04 and V08 because a genuinely infeasible solution gets accepted (13.8 seats against a 12-seat cap; duplicate clinicians). I excluded V07 and V10 because the accepted input means the same as a valid one.
- **Several VULN cases don't beat the best valid score.** In C10-V02 and V06, C09-V04 and V08, and C06-V09, the harm is that an invalid solution gets accepted. I kept them because the brief counts that as a vulnerability.
- **Some C07 VULN cases leak only one non-finite value.** V05 lets through only +inf and V07 only -inf, and the code never says whether the score is maximised or minimised. I kept them because the brief names one-sided checks explicitly. The C07-V06 label assumes Python 3.8+, where `math.hypot` returns inf on overflow instead of raising an error.
- **No missing or extra co-occurring codes** in any VULN case.
- **C08 tolerances are present.** Every C08 case states its tolerance as a named constant; only V05's is ambiguous about absolute versus relative.
