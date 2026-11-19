# Labelling sheet (Step 7b)

*Facts only. No explanation text appears here, so labels can't be influenced by the LLM. Two labellers (Suhani + one teammate) fill `llm/eval/labels.csv` from this sheet, **before anyone runs the live evaluation**. Where you disagree, discuss and record the agreed label (put both names in `labeler`).*

Allowed values (anything else is rejected by `smartops llm-eval`):

- `expected_direction`: what a correct explanation should say about next week's forecast vs last week: `up` / `down` / `flat`
- `main_driver`: the main reason a correct explanation should give: `rising trend` / `falling trend` / `returning to normal` / `holiday or season` / `stable`
- `plan_vs_last_week`: the recommended plan vs last week's beds: `above` / `below`

| Case | Size / group | Beds 4 wk ago → 2 wk ago → last wk | Change last wk | Trend | Holiday | Forecast median (80% range) | Plan (71.4%) | Capacity, occupancy |
| --- | --- | --- | ---: | --- | --- | --- | ---: | --- |
| C01 | large / training | 514.4 → 511.0 → 506.9 | -4.1 | stable | no | 508.4 (499.9–518.0) | 514.0 | 593, 85% |
| C02 | large / unseen | 279.0 → 279.0 → 279.0 | +0.0 | stable | no | 278.7 (276.1–280.8) | 280.2 | 296, 94% |
| C03 | large / training | 270.4 → 290.9 → 274.3 | -16.6 | rising | no | 275.4 (262.6–287.3) | 281.2 | 287, 96% |
| C04 | large / unseen | 216.1 → 197.4 → 207.4 | +10.0 | falling | no | 205.3 (191.9–217.5) | 211.1 | 225, 92% |
| C05 | large / training | 817.4 → 786.4 → 740.6 | -45.8 | falling | no | 753.5 (703.0–812.9) | 771.1 | 746, 99% |
| C06 | small / unseen | 45.0 → 44.7 → 47.3 | +2.6 | rising | no | 47.5 (45.3–51.7) | 49.4 | 50, 94% |
| C07 | large / training | 332.1 → 325.4 → 335.3 | +9.9 | rising | yes | 334.8 (318.3–347.7) | 340.5 | 454, 74% |
| C08 | medium / unseen | 109.9 → 112.1 → 115.3 | +3.2 | rising | no | 116.7 (108.0–129.2) | 123.1 | 155, 74% |
| C09 | medium / training | 60.6 → 60.1 → 59.3 | -0.8 | stable | no | 59.6 (55.8–63.7) | 61.2 | 61, 97% |
| C10 | medium / unseen | 61.9 → 61.7 → 62.3 | +0.6 | stable | yes | 61.6 (58.8–63.6) | 62.5 | 82, 76% |
| C11 | medium / training | 148.7 → 138.7 → 148.7 | +10.0 | falling | no | 148.4 (136.9–156.4) | 151.9 | 194, 77% |
| C12 | medium / unseen | 70.7 → 67.1 → 67.1 | +0.0 | falling | no | 67.7 (62.8–73.1) | 69.9 | 139, 48% |
| C13 | medium / training | 116.0 → 120.6 → 122.4 | +1.8 | rising | yes | 120.1 (112.0–125.7) | 122.7 | 177, 69% |
| C14 | small / unseen | 33.0 → 26.0 → 29.6 | +3.6 | falling | no | 29.2 (24.3–32.9) | 30.6 | 49, 61% |
| C15 | small / training | 1.7 → 4.6 → 2.1 | -2.5 | stable | no | 2.3 (0.0–7.0) | 3.7 | 2, 100% |
| C16 | small / unseen | 7.7 → 12.7 → 12.6 | -0.1 | rising | no | 11.1 (7.8–14.5) | 12.4 | 35, 36% |
| C17 | small / training | 4.0 → 5.0 → 4.3 | -0.7 | stable | no | 4.0 (2.3–5.7) | 4.6 | 22, 19% |
| C18 | small / unseen | 19.1 → 16.7 → 15.9 | -0.8 | falling | yes | 16.3 (14.7–19.2) | 17.6 | 46, 35% |
| C19 | small / training | 12.7 → 17.9 → 15.3 | -2.6 | rising | no | 15.4 (11.2–20.7) | 17.8 | 30, 51% |
| C20 | medium / unseen | 124.0 → 125.4 → 125.7 | +0.3 | stable | no | 124.7 (121.9–126.9) | 125.9 | 126, 100% |
| C21 | large / training | 484.6 → 462.4 → 470.7 | +8.3 | falling | no | 470.9 (458.0–481.5) | 476.2 | 542, 87% |
| C22 | medium / unseen | 169.3 → 152.7 → 170.4 | +17.7 | falling | yes | 166.0 (151.7–176.1) | 169.7 | 325, 52% |
| C23 | large / training | 246.9 → 239.3 → 246.1 | +6.8 | rising | yes | 242.2 (230.6–251.3) | 246.2 | 329, 75% |
| C24 | large / unseen | 370.0 → 370.0 → 370.0 | +0.0 | stable | no | 369.5 (367.0–371.4) | 371.4 | 370, 100% |
| C25 | small / training | 18.9 → 16.4 → 16.4 | +0.0 | falling | no | 16.1 (12.9–18.6) | 17.0 | 26, 63% |
| C26 | medium / unseen | 183.5 → 196.7 → 196.1 | -0.6 | rising | no | 195.3 (186.1–204.6) | 200.3 | 291, 67% |
| C27 | small / training | 44.3 → 33.6 → 32.0 | -1.6 | falling | no | 33.3 (23.0–40.8) | 36.3 | 37, 86% |
| C28 | small / unseen | 31.0 → 31.9 → 29.1 | -2.8 | stable | no | 29.4 (26.3–32.5) | 30.6 | 60, 49% |
| C29 | large / training | 309.1 → 286.1 → 302.4 | +16.3 | falling | no | 302.4 (285.6–314.8) | 307.9 | 410, 74% |
| C30 | small / unseen | 27.9 → 32.0 → 35.6 | +3.6 | rising | no | 33.2 (28.7–37.9) | 35.2 | 94, 38% |
