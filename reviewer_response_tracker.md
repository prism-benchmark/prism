# PRISM Reviewer Response Tracker

This document consolidates the concerns and questions in `reviewers.md`. Repeated
concerns are grouped once and mapped to every reviewer who raised them.

## Priority legend

- **P0 — Acceptance blocker:** Central reason for a low score.
- **P1 — Major qualification:** Important experiment, interpretation, or scope issue.
- **P2 — Revision:** Reproducibility, consistency, or presentation issue.

## Reviewer overview

| Reviewer | Rating | Main position |
|---|---:|---|
| HRys | 4 — Borderline accept | Valuable framework, but construct validity, circular flaw references, and system confounding weaken the strongest claims. |
| rkTr | 5 — Accept | Strong contribution, but leave-one-reviewer-out flaw evaluation and prominent accept/reject analysis are needed. |
| dQoh | 2 — Reject | Heavy judge dependence, questionable novelty semantics, recall incentives, and contamination risk undermine benchmark reliability. |
| R7Eh | 2 — Reject | Absence of human validation is a critical benchmark-quality problem; several metric and data-quality assumptions are untested. |

---

## CV — Construct validity and human validation

**Priority:** P0  
**Raised by:** HRys, rkTr, dQoh, R7Eh

### Problems

- PRISM's formulas are deterministic, but their inputs remain subjective LLM labels.
- Decomposition improves traceability but does not establish correctness.
- No human validation is reported for intermediate extraction, classification, or scoring.
- The paper does not show that PRISM scores agree with expert judgments of review quality.
- Zero-shot prompt choices are not compared with alternative prompting strategies.

### Questions to answer

- Does decomposition reduce evaluator bias or merely structure it?
- How accurate are the ADU, novelty-claim, flaw, and ARC labels?
- Do experts agree with PRISM's dimensional scores and system rankings?
- How frequently does each pipeline fail, and what are the common error types?

### Required evidence

- [ ] Conduct a blinded expert annotation study.
- [ ] Report per-stage F1, weighted kappa, or ICC.
- [ ] Correlate PRISM scores with expert dimensional rankings.
- [ ] Include representative disagreements and error frequencies.
- [ ] Compare zero-shot and few-shot prompts on a validation subset.

### Response status

- [ ] Analysis complete
- [ ] Results inserted into rebuttal
- [ ] Paper revised

### Notes/results

> Add sample size, annotation protocol, agreement results, and conclusions here.

---

## FG — Circular flaw ground truth

**Priority:** P0  
**Raised by:** HRys, rkTr, dQoh

### Problems

- The evaluated reviewer contributes flaws to its own reference set.
- High-volume systems can enlarge the target against which they are evaluated.
- Flaw validity and severity remain determined by an LLM judge.
- Low-quality human criticisms may enter the candidate pool.

### Questions to answer

- Does Reviewer2 still lead when its own flaws are excluded?
- How are unique but valid flaws handled under leave-one-reviewer-out evaluation?
- How sensitive are results to human-only, LLM-only, and expert reference sets?

### Required evidence

- [ ] Build a leave-one-reviewer-out reference set for every evaluated source.
- [ ] Report critical and minor recall under leave-one-reviewer-out evaluation.
- [ ] Report human-only and LLM-only sensitivity analyses.
- [ ] Construct an expert-adjudicated flaw bank on the human-validation subset.
- [ ] Report whether system rankings change.

### Response status

- [ ] Analysis complete
- [ ] Results inserted into rebuttal
- [ ] Paper revised

### Notes/results

> Insert leave-one-reviewer-out results and ranking changes here.

---

## FV — Flaw recall, verbosity, and nitpicking

**Priority:** P0  
**Raised by:** HRys, rkTr, dQoh

### Problems

- Recall rewards systems that generate many criticisms.
- Valid but trivial nitpicks can improve recall without increasing review utility.
- Recall alone does not measure how much noise authors must inspect.
- Reviewer2's advantage may partly reflect review length.

### Questions to answer

- What are each system's precision and F1?
- Does Reviewer2 still lead under equal critique budgets?
- How many critical flaws appear among the first \(k\) criticisms?

### Required evidence

- [ ] Report precision and F1.
- [ ] Report recall at \(k\).
- [ ] Report length-matched recall.
- [ ] Separate critical and minor findings.
- [ ] Reframe flaw recall as diagnostic sensitivity rather than overall quality.

### Response status

- [ ] Analysis complete
- [ ] Results inserted into rebuttal
- [ ] Paper revised

### Notes/results

> Insert precision, F1, recall-at-k, and length-controlled results here.

---

## JR — Judge dependence and robustness

**Priority:** P0  
**Raised by:** HRys, dQoh, R7Eh

### Problems

- Gemini 2.5 Flash Lite is the primary evaluator.
- MiMo is evaluated on only 250 papers.
- Different model families, versions, and prompts may change fine-grained labels.
- The evaluator may prefer LLM-like structure, verbosity, or explicit premises.
- Applying the same judge to all sources does not eliminate systematic bias.

### Questions to answer

- Why is the robustness analysis limited to 250 papers?
- How much do Gemini and MiMo agree on individual labels?
- Are system rankings stable across evaluators?
- Does the evaluator favor LLM-generated reviews over human prose?

### Required evidence

- [ ] Report inter-judge agreement for every pipeline.
- [ ] Report ranking stability with bootstrap confidence intervals.
- [ ] Add length-controlled comparisons.
- [ ] Add a third evaluator or expand the existing sample if feasible.
- [ ] Use expert annotations as an external anchor.
- [ ] Describe the 250-paper result as preliminary sensitivity evidence.

### Response status

- [ ] Analysis complete
- [ ] Results inserted into rebuttal
- [ ] Paper revised

### Notes/results

> Insert agreement, ranking stability, and confidence intervals here.

---

## NV — Meaning of the novelty metric

**Priority:** P0  
**Raised by:** HRys, dQoh, R7Eh

### Problems

- A high score means a novelty-related claim is grounded in retrieved literature.
- The score does not establish the manuscript's objective novelty.
- The current name encourages readers to interpret it as novelty correctness.
- Positive and negative novelty claims require different verification logic.
- Failure to retrieve contradictory work does not prove novelty.

### Questions to answer

- What exactly does the novelty score validate?
- How are "novel" and "not novel" claims verified differently?
- Does literature grounding imply agreement with human novelty judgment?

### Required changes

- [ ] Rename the dimension to **Literature Grounding of Novelty Claims**.
- [ ] Separate grounding, stance, claim selection, and human agreement.
- [ ] Treat missing evidence as unverified rather than supported.
- [ ] Restore the existing claim-level agreement analysis.
- [ ] Revise the abstract, introduction, tables, figures, and conclusion consistently.

### Response status

- [ ] Terminology revised
- [ ] Analysis restored
- [ ] Results inserted into rebuttal
- [ ] Paper revised

### Notes/results

> Record the final metric name and claim-level agreement results here.

---

## NF — Abstract-only novelty evidence

**Priority:** P1  
**Raised by:** R7Eh

### Problems

- Candidate prior work is represented using only its title and abstract.
- Relevant evidence may appear only in the method, experiments, or appendix.
- A correct claim may be labeled unsupported because the evidence was not retrieved.

### Questions to answer

- How often does full-text evidence change a verdict?
- Why was full text not used?
- Is unavailable evidence treated as contradiction or uncertainty?

### Required evidence

- [ ] Run full-text retrieval on a representative subset.
- [ ] Report the verdict-change rate.
- [ ] Introduce an unverified category for insufficient evidence.
- [ ] Scope the current metric as abstract-level retrievable grounding.

### Response status

- [ ] Analysis complete
- [ ] Results inserted into rebuttal
- [ ] Paper revised

### Notes/results

> Insert full-text subset size and verdict-change rate here.

---

## BC — Baseline implementation confounding

**Priority:** P1  
**Raised by:** HRys

### Problems

- Reviewer2 and TreeReview do not use their original generation backbones.
- Observed differences combine framework, backbone, context length, and decoding settings.
- The experimental design does not support architecture-level causal conclusions.

### Questions to answer

- Are these the published systems or adaptations?
- Which changes come from the review framework versus the backbone?
- Would rankings persist under a shared backbone?

### Required changes

- [ ] Rename the configurations **Reviewer2-style** and **TreeReview-style**.
- [ ] Put exact backbone names in tables and captions.
- [ ] Remove architecture-level causal claims.
- [ ] Run a shared-backbone comparison if feasible.
- [ ] Clearly distinguish official systems from local adaptations.

### Response status

- [ ] Terminology revised
- [ ] Claims revised
- [ ] Additional analysis complete

### Notes/results

> Record the final system names and any shared-backbone results here.

---

## HB — Human baseline comparability

**Priority:** P1  
**Raised by:** HRys, rkTr, R7Eh

### Problems

- Multiple human reviews may be concatenated while each LLM produces one review.
- Humans and LLMs may receive different manuscript representations.
- Humans can inspect rendered figures, while some LLM systems receive text only.
- "Human ground truth" overstates the role of human reviews.

### Questions to answer

- Is the human score calculated per individual review or per concatenated bundle?
- Did humans and LLMs receive equivalent evidence?
- Is this a controlled comparison or a naturalistic reference comparison?

### Required changes

- [ ] Score individual human reviews before averaging within each paper.
- [ ] Normalize claim and comment counts per review.
- [ ] Disclose differences in manuscript representation.
- [ ] Use **human reference baseline**, not **human ground truth**.
- [ ] Describe the comparison as naturalistic if inputs cannot be matched.

### Response status

- [ ] Human scores recomputed
- [ ] Terminology revised
- [ ] Paper revised

### Notes/results

> Record how human reviews were aggregated and whether recomputation changes results.

---

## HQ — Human review quality and possible LLM assistance

**Priority:** P1  
**Raised by:** HRys, R7Eh

### Problems

- Public OpenReview reviews vary in quality.
- Inclusion and exclusion criteria are unclear.
- Recent human reviews may contain undisclosed LLM assistance.
- Low-quality human criticisms may enter the flaw reference set.

### Questions to answer

- Were incomplete or low-confidence reviews filtered?
- Were reviews screened for suspected LLM assistance?
- Would results change on pre-LLM reviews?
- Do results vary with reviewer confidence?

### Required evidence

- [ ] Document exact inclusion and exclusion criteria.
- [ ] Stratify results by reviewer confidence or quality indicators.
- [ ] Add a pre-LLM human-review sensitivity cohort if feasible.
- [ ] Add undisclosed LLM assistance as a limitation.

### Response status

- [ ] Criteria documented
- [ ] Sensitivity analysis complete
- [ ] Paper revised

### Notes/results

> Insert review filtering and confidence-stratified results here.

---

## DA — Depth-of-Analysis metric design

**Priority:** P1  
**Raised by:** R7Eh

### Problems

- One premise can support several claims, but the global premise ratio does not model those links.
- Unsupported clarity comments and unsupported methodological claims contribute similarly.
- The scalar score measures evidence density rather than complete claim support.
- RQ1 is framed too much like a binary deep-versus-shallow question.

### Questions to answer

- How does PRISM handle one premise supporting several claims?
- Why are aspects not weighted by scientific importance?
- Does the score measure depth consistently across every claim?

### Required changes

- [ ] Clarify that premise ratio measures evidence density.
- [ ] Add claim-premise coverage as an ablation.
- [ ] Report per-aspect DoA prominently.
- [ ] Rephrase RQ1 as: "To what degree, and across which scientific aspects, do reviewers substantiate their judgments with grounded evidence?"

### Response status

- [ ] Metric description revised
- [ ] Ablation complete
- [ ] RQ1 revised

### Notes/results

> Insert claim-premise coverage results and final RQ1 wording here.

---

## QC — Overall paper-quality calibration

**Priority:** P1  
**Raised by:** rkTr

### Problems

- Human review metrics differ between accepted and rejected papers.
- Most LLM metrics remain nearly invariant across decision groups.
- This qualifies any broad statement that LLMs already match or beat humans.
- Final decisions are not independent gold labels because they partly depend on human reviews.

### Questions to answer

- Can LLM reviewers discriminate stronger from weaker papers?
- Why is this result only in the appendix?
- How does it qualify the specialist-system conclusion?

### Required changes

- [ ] Move the accept/reject result into the main paper.
- [ ] Describe it as criterion-related evidence, not independent validation.
- [ ] Remove broad "beat humans" language.
- [ ] Emphasize local capability versus holistic calibration.

### Response status

- [ ] Main-paper text revised
- [ ] Abstract revised
- [ ] Rebuttal response drafted

### Notes/results

> Record the final main-paper placement and revised conclusion here.

---

## DC — Training-data contamination

**Priority:** P1  
**Raised by:** dQoh, R7Eh

### Problems

- Public papers and OpenReview content may have appeared in model training data.
- Anonymizing author names does not prevent content memorization.
- Older papers help detect LLM-assisted human reviews but may be more likely to appear in model training data.

### Questions to answer

- Could models be reviewing memorized papers?
- Does performance differ across venue-years?
- Is there a post-model-cutoff or private holdout?

### Required changes

- [ ] Add contamination as a formal limitation.
- [ ] Report results by publication date or venue-year.
- [ ] Add a post-cutoff or private holdout if available.
- [ ] Keep pre-LLM human-review analysis separate from model-contamination analysis.

### Response status

- [ ] Limitation revised
- [ ] Temporal analysis complete
- [ ] Holdout analysis complete

### Notes/results

> Insert temporal trends and holdout details here.

---

## CL — Claim strength and terminology

**Priority:** P1  
**Raised by:** HRys, rkTr, dQoh

### Problems

- "Objective," "ground truth," "beat humans," "solved," and "human-like" exceed the evidence.
- "Zero critical hallucinations" is based on evaluator labels.
- Constructiveness claims conflict with DeepReview's reported score.

### Questions to answer

- Are systems better reviewers or only higher-scoring under particular PRISM metrics?
- Which conclusions remain after judge and reference-set sensitivity analyses?

### Required changes

- [ ] Qualify every result by metric, evaluator, and evaluated configuration.
- [ ] Replace **ground truth** with **consensus reference set**.
- [ ] Replace **zero hallucinations** with **none labeled by the evaluator**.
- [ ] Correct the constructiveness contradiction.
- [ ] Remove claims that prioritization is "solved."

### Response status

- [ ] Abstract revised
- [ ] Introduction revised
- [ ] Results revised
- [ ] Conclusion revised

### Notes/results

> Record the final claim language here.

---

## RP — Reproducibility and resource access

**Priority:** P2  
**Raised by:** HRys, R7Eh

### Problems

- One reviewer could not find the code or dataset.
- Some reviewers rated reproducibility only partly satisfactory.
- Resource links may not be sufficiently visible.

### Questions to answer

- Are both links accessible without authentication?
- Are exact reproduction commands and intermediate outputs available?

### Required actions

- [ ] Test the dataset link while logged out.
- [ ] Test the code link while logged out.
- [ ] Put both links prominently in the paper.
- [ ] Add exact commands, versions, API dates, and prompt files.
- [ ] Document total compute and API usage.

### Response status

- [ ] Links verified
- [ ] Documentation revised
- [ ] Rebuttal response drafted

### Notes/results

> Record verification date and any access problems here.

---

## PR — Presentation and consistency

**Priority:** P2  
**Raised by:** R7Eh

### Problems

- Figure 1 contains the typo "Agrument."
- Metric names and conclusions are inconsistent across the paper.

### Required actions

- [ ] Correct "Agrument."
- [ ] Proofread every figure.
- [ ] Synchronize metric names across text, tables, and figures.
- [ ] Verify that abstract, results, appendix, and conclusion report consistent values.

### Response status

- [ ] Figures corrected
- [ ] Full-paper consistency pass complete

### Notes/results

> Record corrected figures and terminology here.

---

## Recommended execution order

1. [ ] Revise claim strength and terminology.
2. [ ] Rename and clarify the novelty metric.
3. [ ] Clarify baseline identities and the human reference.
4. [ ] Move accept/reject calibration into the main paper.
5. [ ] Verify resource links and fix presentation errors.
6. [ ] Restore existing novelty-agreement analysis.
7. [ ] Run leave-one-reviewer-out flaw evaluation.
8. [ ] Add flaw precision, F1, recall-at-k, and length controls.
9. [ ] Recompute individual human-review scores.
10. [ ] Expand judge-robustness reporting.
11. [ ] Conduct the blinded human-validation audit.
12. [ ] Run full-text novelty, temporal holdout, and shared-backbone experiments.

## Rebuttal completion checklist

- [ ] Every reviewer question has a direct answer.
- [ ] Every new numerical claim is supported by completed analysis.
- [ ] No promised experiment is described as completed before results exist.
- [ ] New results are consistent across the rebuttal, paper, tables, and figures.
- [ ] The rebuttal leads with human validation and leave-one-reviewer-out results.
- [ ] Limitations are conceded directly rather than defended through procedural consistency.
