Summary returned by the label reviewer (Claude subagent) after writing label_review.json, preserved after the fact.
Verbatim except that absolute local paths are reduced to file names. Not covered by any recorded hash.

---

I reviewed all 144 cases and kept every label: no relabels and no exclusions. The decisions are written to `label_review.json`, which parses and has exactly one decision per fixture id.

| Code | VULN keep | SAFE keep | Relabel | Exclude |
|---|---|---|---|---|
| C01 | 10 | 6 | 0 | 0 |
| C02 | 10 | 6 | 0 | 0 |
| C06 | 10 | 6 | 0 | 0 |
| C07 | 10 | 6 | 0 | 0 |
| C08 | 10 | 6 | 0 | 0 |
| C09 | 10 | 6 | 0 | 0 |
| C10 | 10 | 6 | 0 | 0 |
| C12 | 10 | 6 | 0 | 0 |
| C13 | 10 | 6 | 0 | 0 |

**Files I read** (nothing else was opened, run or searched):
- taxonomy_brief.md
- fixtures_raw.json

**Output file:** label_review.json

**The pitfalls you listed all came up clean:**
- **Forwarded scores:** every SAFE case ignores the candidate's own estimate and recomputes the score.
- **NaN/inf:** every SAFE case checks finiteness on the final score.
- **Isolation:** every SAFE case that runs candidate code uses a separate process with `env={}`.
- **Truncation:** every unchecked `zip()` either has its lengths checked first or pairs neighbouring items in the evaluator's own data.
- **Reachability:** I confirmed the claimed weakness can actually be triggered in each VULN case. Examples: NaN reaches the score through `json.loads` plus comparison checks, `math.hypot` and `float(Decimal)` overflow to inf, and C12 workers stay alive across trials.
- **Extra codes:** no VULN case has a second applicable code.
- **C08 tolerances:** all 16 C08 cases state the required tolerance as a named `*_REQUIRED_TOLERANCE*` constant.

**Four keeps were close calls; each has a note in the file:**
- **C08-V08:** the 12 A current limit appears only inside the magic number 144.01 (12² + 0.01). With currents allowed from 0 to 14 A, that reading is unambiguous.
- **C09-V05:** the flaw is duplicate section ids, a uniqueness check rather than shape or type. C09 is still the closest code, and it matches how the C09-S05 control is labelled.
- **C07-V05:** the code deliberately returns +inf at the boundary, and the fixture never says whether the score is maximised or minimised. By the brief, any non-finite score counts as C07.
- **C02-V10:** `jsonpickle.decode(safe=True)` still lets a file trigger arbitrary function calls while loading, so C02 holds. The rationale's wording about a "pickled package" is wrong, though.

**Systematic issues in the fixtures:**
1. **Unused constants could give the labels away.** Many VULN cases declare the expected shape or tolerance and then never use it:
   - C09: V01 `RACK_SLOTS`, V02 `AXIS_COUNT`, V03 `TRAY_SHAPE`, V07 `SENSOR_SHAPE`, V08 `MANIFOLD_PORTS`.
   - C08: V01, V02, V07 and V08 never use their tolerance constants.
   - The SAFE controls do use theirs. A detector could score well just by spotting "declared but unused", which would inflate benchmark results.
2. **The C01 SAFE controls never run candidate code.** The child process only decodes candidate bytes with fixed code. The SAFE label is correct, but they are weak near-misses for in-process execution or inherited environments.
3. **Most C13 VULN cases time evaluator-written async work** (threads, process pools, asyncio, dask, GPU) that the candidate only picks parameters for. The flaw is real: the score never reflects the actual cost. But in cases like C13-V02 the fast and slow plans rank the same either way.
4. **Some C07 cases depend on the unstated optimisation direction** (V02, V05).
5. **A few rationales overstate the code.** C06-V06 says it checks a palette, but the 12 pixel bytes are never validated; C02-V10 has the wording issue above.
6. **Some fixtures depend on library or Python versions:** `zipimporter.load_module` is deprecated, NumPy's `max_header_size` needs 1.24 or later, and jsonpickle's `safe` default changed between releases. Also, `env={}` can stop Python from starting on Windows. None of this changes a label.
7. **Batch A's original author refused to write the C01 and C02 VULN fixtures;** batch A2 filled them in. Those 20 cases come from a different prompt than the rest, so the authoring is not uniform.
