# StrandGuard — Application-Driven Methodology Roadmap

**Project:** StrandXAI → StrandGuard
**Status:** Proposed only. No new experiments are authorized to begin until the current Step 8 scientific audit is reviewed.
**Primary goal:** Develop and validate a **calibrated, selective explanation-reliability method** for genomic AI. Demonstrate practical utility on a real biomedical application, initially *Mycobacterium tuberculosis* rifampicin resistance and rpoB-associated variants, if data and label feasibility are confirmed.

## Relationship to existing work

- **Steps 1–7: Complete.** Preserve all code, results, and scientifically qualified conclusions.
- **Step 8: Final scientific validation/audit; await the results and scientific review.** The GitHub status must be updated from executed evidence, not from this plan. Resolve the matched 101-bp real/synthetic cohort-size comparison, reference-region leakage risk, model/strand controls, statistical claims, and whether an additional real-background transformer analysis is feasible.
- **Steps 9–14 below: Proposed, not started.** They build on Step 8. Do not begin them automatically when a tool or agent finishes its current task.

## Core methodological hypothesis

Prior StrandXAI results show that prediction accuracy, reverse-complement (RC) prediction/explanation agreement, evidence localization, and perturbation-based faithfulness can disagree. A new method should provide a **sample-level, calibrated reason to trust or flag an explanation**, not merely another benchmark that reports disagreement.

**Provisional name:** StrandGuard — Calibrated Reliability Assessment of Genomic Explanations Using Strand Consistency and Biological Counterfactuals.

The research contribution must be algorithmic and quantitatively defensible: construct an explanation-reliability/nonconformity score from RC-aligned explanation behavior, mutation-aware counterfactual sensitivity, and uncertainty across valid evaluator operators; calibrate a selective reporting/abstention rule on held-out data; and evaluate error-detection or risk–coverage utility. A simple weighted sum of existing scores is a **baseline**, not sufficient novelty on its own.

Do **not** present a finite-sample error guarantee unless its assumptions and target definition are justified and tested. An independently defined, biologically meaningful explanation-error target is essential; mutation catalogue overlap alone is an imperfect proxy for model faithfulness.

## Step 9 — Biomedical feasibility and data/label provenance

**Purpose:** Decide whether a rigorous application can be executed at all before committing to a modeling claim.

- Explore CRyPTIC and other legally usable *M. tuberculosis* isolate-level whole-genome and drug-susceptibility data, initially rifampicin resistance. Verify actual access, consent/licensing and genome/phenotype matching; do not assume requested fields exist.
- Examine the WHO resistance-mutation catalogue as **independent biological supporting evidence**, not as phenotype ground truth or as a label source that leaks into training.
- Inventory rpoB alleles, susceptible/resistant phenotypes, lineage, study/site, sequencing/platform and quality metadata, genotype confidence, ambiguity/heteroresistance and resistance prevalence.
- Specify mapping of whole-genome variants to reference coordinates and both strand orientations. Audit train/test leakage due to shared isolates, lineage, clonality, variant recurrence, study/site, and related genomic segments.
- Define independent outcomes: (a) phenotype prediction correctness; (b) explanation's localization of supported resistance-associated evidence as a **proxy**, with unknown/novel variants and resistance mechanisms acknowledged.
- **Go/no-go gate:** An isolate-matched, minimally confounded cohort with enough clinically relevant positives/negatives, independent evaluation groups, and valid licensing. Otherwise document why and choose another well-annotated phenotype, not fabricated labels.
- **Deliverable:** `reports/step_09_application_feasibility.md` and dataset/provenance manifests, including leakage and bias risks.

## Step 10 — Resistance prediction and biological controls

**Purpose:** Create a credible real-world prediction task before evaluating its explanations.

- Train suitable sequence/variant-based predictors; compare at least a transparent genotype/rule baseline, a well-calibrated conventional ML baseline, and one neural model where feasible. Do not require a large transformer if unsuitable for whole-genome context.
- Pre-register isolate-level and lineage/site-aware splits; validation-only tuning; separate held-out test. Audit lineage, GC, coverage, batch, and variant-frequency shortcuts.
- Report AUROC, AUPRC, balanced accuracy, per-lineage sensitivity/specificity, calibration and uncertainty; beware phenotype class imbalance.
- Verify that reverse complementation preserves biological labels and map variant coordinates correctly. Evaluate model responses on validated variant edits and matched biological controls without assuming every edit has a known causal effect.
- **Go/no-go gate:** A predictive model and controls that generalize meaningfully beyond obvious lineage/site shortcuts, with enough independent error/explanation examples to measure reliability.
- **Deliverable:** `reports/step_10_amr_prediction.md`.

## Step 11 — StrandGuard algorithm: selective genomic explanations

**Purpose:** Introduce one novel, testable method rather than only diagnosing problems.

- Construct per-isolate diagnostic features from (i) RC-aligned prediction and attribution consistency; (ii) biologically valid, reference-aware mutation/counterfactual perturbation responses; (iii) operator-induced evaluator variability and score uncertainty.
- Distinguish **model-prediction uncertainty** from **explanation reliability**; avoid using class confidence as a disguised explanation metric.
- Propose a principled scoring/calibration mechanism with a clearly defined objective, target and computational complexity. Explore selective prediction/explanation with a held-out calibration set; specify what a "flagged explanation" means.
- Establish an external explanation-error proxy (e.g. mismatch with independently catalogued resistance evidence, mutation sensitivity with caveats, or controlled known-ground-truth edits). Report uncertainty and imperfect ground truth explicitly.
- Separate training, calibration and test sets and never optimize a score on the held-out test.
- **Go/no-go gate:** An implementable algorithm that returns a reproducible sample-level reliability/abstention output and has measurable diagnostic targets independent of the method's own inputs.
- **Deliverable:** `src/strandxai/strandguard/` and `reports/step_11_strandguard_method.md`.

## Step 12 — Rigorous comparative evaluation and ablations

**Purpose:** Determine whether StrandGuard adds value beyond simple existing controls.

- Baselines: prediction confidence alone, RC-disagreement alone, one-operator faithfulness alone, operator-variance alone, random flagging, an uncalibrated weighted sum, and strong calibrated/ensemble methods where appropriate.
- **Primary outcome:** Ability to detect erroneous or unsupported explanations at the same review budget / accepted coverage, reported as error-detection AUROC/AUPRC, sensitivity at fixed false-positive rate, and **risk–coverage curves**. Do not claim clinical usefulness from prediction accuracy alone.
- Test calibrated error rates and their confidence intervals on unseen isolates; condition on lineage, study, mutation rarity, resistance phenotype and sequencing quality.
- Ablate every signal, counterfactual class, calibration step and RC component. Probe whether the method predicts model correctness rather than explanation reliability.
- Use paired tests/cluster bootstrap over isolates or independent study groups; pre-specify key comparisons and multiplicity control.
- **Go/no-go gate:** Reproducible, statistically supported improvement over strong simple baselines on held-out data, not just improved training metrics.
- **Deliverable:** `reports/step_12_strandguard_evaluation.md`.

## Step 13 — External validation and utility

**Purpose:** Show that the method is useful outside one easy or tightly curated sample population.

- Evaluate a truly independent isolate cohort/site/platform and, if feasible, a second resistance phenotype/variant family (for example isoniazid-associated regions) **only after validating data and labels**.
- Stress-test unseen variants, rare lineages, sequencing-error perturbations, domain shift and uncertain catalogue evidence.
- Quantify triage utility: at a fixed number of explanations flagged for expert review, how many incorrect/unsupported cases are recovered beyond confidence-only and RC-only baselines?
- Analyze failure modes and bias by lineage/study and variants with unknown mechanisms. No clinical-deployment or patient-benefit claims without prospective/clinical validation.
- **Go/no-go gate:** External validation of application utility; if not, retain a research-methods claim and narrow the venue/abstract.
- **Deliverable:** `reports/step_13_external_validation.md`.

## Step 14 — Manuscript and venue decision (only after evidence review)

- Select the paper's central contribution from results actually achieved; do not presume a novel method is already validated.
- Candidate venues: ISMB/ECCB or RECOMB for biological-methodological novelty; ICML/NeurIPS if a generally applicable learning/evaluation method with broader-than-genomics evidence is demonstrated; Bioinformatics or a methods journal if the strongest contribution is a validated genomic tool. Nature Methods requires particularly compelling breadth and experimental validation.
- Create related-work/novelty comparison, consolidated claims table, figures, ablations, limitations, data/code availability and manuscript outline. Choose venue based on fit and verified current deadlines.
- **Deliverable:** `docs/manuscript_outline.md` and a draft **only when explicitly requested**.

## Mandatory scientific safeguards and project workflow

1. No patient-specific diagnosis, treatment recommendations, or clinical deployment claims; this is a retrospective research/decision-support evaluation.
2. Distinguish known drug resistance variants, true causal mechanisms, model reliance, and imperfect explanation gold standards.
3. Treat phenotype labels and mutation catalogues as separate provenance sources; avoid circular validation and label leakage.
4. Make comparisons paired and study/lineage aware. Document limitations and statistical uncertainty, not just rank tables.
5. Maintain reverse-complement coordinate correctness and tokenizer resolution distinctions from Steps 1–7.
6. Use versioned configurations, fixed splits, SHA-256 manifests and cluster storage for large data. Run GPU work on SLURM compute nodes, never login nodes.
7. For **each future step**, add its code, small machine-readable results and figures, a scientific report, tests, and roadmap/index updates; commit and push to the existing private repository only when that step has actually been executed.
8. If any go/no-go gate fails, report the failure and revisit the application/method rather than forcing an expected result.
9. **Execution lock:** No StrandGuard experiments, downloads or manuscripts until Step 8 is reviewed and the next individual step is explicitly authorized.

## Intended central paper question

**Can a biologically grounded, calibrated, strand-aware explanation-reliability method detect unsupported genomic AI evidence better than confidence and conventional faithfulness metrics, and reduce the number of misleading explanations presented for expert review?**

This is a **research hypothesis**, not a conclusion.
