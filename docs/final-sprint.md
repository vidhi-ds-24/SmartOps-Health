# Final sprint: what everyone does by Tue 11/17 11:59 pm

*Written 2026-11-16 (Mon night), after the LLM live run. Supersedes
`docs/plan-to-submission.md` for the next 48 hours. Writer: Vidhi.*

**Deadline:** slides on Canvas by **Tue 11/17, 11:59 pm**. That is also the **project freeze**:
no code or spec changes after this point. The written doc and zip are due **Mon 11/23 11:59 pm**;
we handle them this week after the talk.

---

## Where we are, as of Mon night

- **Data + model ladder + staffing + final test:** ✅ frozen 11/15 at commit `fbb4a5f`,
  test opened once.
- **LLM explanation interface:**
  - Code and 183 tests ✅ merged to the `llm-interface` branch.
  - 30 cases, frozen facts ✅.
  - **Labels:** written by Suhani ✅, reviewed by Vidhi ✅ (counts as the 2nd labeller for
    the course rule).
  - **Live run (30 cases × Claude Opus 5.5):** ✅ done.
  - **Automatic scores (from the replay):**
    - 30 / 30 passed the number check on the first try;
    - 0 retries, 0 template fallbacks;
    - `direction_auto_correct` is only 2 / 30 but that is a weak regex (many labels are
      "flat"; the LLM says "slightly above" / "0.3% above last week"). Human scoring
      gives the real signal.
- **Monthly baseline (TA's request):** 📝 spec written (`docs/monthly-baseline-spec.md`),
  Madhav owns the build. Validation only; we do **not** rescore test.
- **Slide drafts on disk:** `docs/slides/vidhi-uncertainty-staffing.md`,
  `docs/slides/suhani-llm-interface.md`.

---

## Tuesday ground rules

1. **Nothing in the model, staffing or LLM code changes after this point.** Bugs become
   doc footnotes, not fixes.
2. **Never run `uv run smartops final-test`** again. Graders may, we won't.
3. **Branch model from now on:** every task below goes on its own branch from `main`, one
   PR per task, reviewed by a teammate. The `llm-interface` branch should be merged into
   `main` tonight by Suhani, who is integration lead.
4. **Timed run-through at a time everyone confirms on Tuesday (aim for 4–6 pm).** 7 minutes
   with a hard stop; slot 1 min for Q&A rehearsal.

---

## Per person

### Suhani (integration + LLM lead)

**Must do:**

1. **Merge `llm-interface` into `main`** (your PR, your merge).
2. **Step 7d human scoring.** Open `llm/eval/results.csv`. For each of the 30 rows, fill:
   - `direction_confirmed`, `driver_correct`, `unsupported_claim`: `y` or `n`;
   - `clarity_llm` and `clarity_template`: 1–3 each, with the column labels covered if
     possible.
3. **Print the summary:** `uv run smartops llm-eval --human-summary`.
4. **Paste the numbers** into the placeholder blocks in:
   - `README.md` → "LLM explanation interface" section;
   - `docs/slides/suhani-llm-interface.md` → the "Placeholder for after the live run"
     block, and pick one of the three deletion-test verdicts.
5. **Build your one slide** from `docs/slides/suhani-llm-interface.md`.
6. **Assemble the team deck** in Google Slides (or whatever we pick in the morning).
7. **Fill your row in `CREDITS.md`** (one line: which AI assistant, for what).
8. **Rehearse.**

**You lead the Canvas submission Tuesday night.**

### Madhav (model lead)

**Must do:**

1. **Build the monthly baseline** per `docs/monthly-baseline-spec.md`. About 1 hour.
   Validation only. One row in `baselines.py`, one small test, one row in the README
   validation table, one sentence saying we did not rescore test.
2. **Update your model-ladder slide** with that row.
3. **Fill your row in `CREDITS.md`.**
4. **Rehearse** your part: the ladder, momentum φ ≈ −0.15 (the professor's "rate of
   change" answer), and one failure case.

### Jiyao (data lead)

**Must do:**

1. **Clean-machine test:** fresh `git clone` of `main` on your laptop, follow the
   README's install + `smartops data` + `smartops ladder` + `smartops staffing` steps,
   note every snag.
2. **Write the "For graders: run it locally" section** at the top of the README (what to
   install, the exact commands in order, which numbers they should see, how long each step
   takes). Pull requests reviewed by Suhani.
3. **Fill your row in `CREDITS.md`.**
4. **Rehearse** the data slide: the HHS dataset, the suppression sentinel, the counts.

### Vidhi

**Must do tonight (Mon):**

1. Commit the LLM outputs and the monthly-baseline spec:
   ```bash
   git add llm/calls.jsonl llm/eval/results.csv docs/monthly-baseline-spec.md docs/final-sprint.md
   git commit -m "LLM: live run of 30 cases (30/30 pass first try); monthly-baseline spec; final-sprint doc"
   git push
   ```
2. **Send Madhav the monthly-baseline PDF** on Desktop, or link him to
   `docs/monthly-baseline-spec.md`.
3. **Message the team** with the link to this doc and the Tuesday run-through time.

**Must do Tuesday:**

1. **Finalize your three slides** from `docs/slides/vidhi-uncertainty-staffing.md`. Drop in
   the two charts from `docs/figures/`: `test_cost_saving.png` and `test_calibration.png`.
2. **Email the professors** about the presentation date (you were going to ask about
   moving it).
3. **Rehearse** your part: the staffing cost framing, calibration, surge weeks as the
   failure case.
4. **Review the team deck** before the run-through.

---

## Shared checklist for the run-through (Tue afternoon)

- Timer visible to the speaker.
- Slide structure follows the course: 2 min what / 2 min how we worked / 3 min results.
- Results part names one failure case out loud (Vidhi's surge-week slide).
- One person watches speakers, one watches slides, one watches time.
- Every speaker rehearses the Q&A row from their slide draft.
- Who presents which slide: Jiyao (data), Madhav (ladder), Vidhi (uncertainty + staffing +
  failure case), Suhani (LLM). Confirm in the morning.

---

## After Tuesday (not for this week's crunch)

Written doc (3–4 pages) and zip, due Mon 11/23 11:59 pm:

- **Doc** assembles what's already in `docs/` into the course website's required sections,
  with a half-page systems-and-toolchains section, a contributions paragraph, and the
  numbers behind every slide claim. Vidhi assembles, each lead writes their section.
- **Zip:** Jiyao builds it per the course rule (must include `data/raw/`, `data/clean/`,
  `uv.lock`, `README.md`, code, `llm/calls.jsonl` and the labelled cases; must not include
  `.env`, `.venv`, `mlruns/`, stray `models/<id>/` folders, or any secret). Suhani
  submits.
