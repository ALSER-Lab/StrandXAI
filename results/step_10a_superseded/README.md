# Step 10A — superseded results (preserved, not deleted)

These are the original Step 10A outputs from SLURM job `493322`, commit
`2514d7d`. They are retained as historical findings. **They are superseded by
`results/step_10a/`** following the corrective audit, for four reasons found in
review:

1. **Unsafe pruning.** The exact search used the bound
   `d >= |A xor B| - |skip_a| - |skip_b|` over (position, allele) codes. That is
   invalid: a multi-allelic position contributes two code entries but only one
   difference, so the expression can exceed the true distance and prune a
   genuinely close pair. A constructed pair at true distance 20 with one
   multi-allelic position scored 21 and was discarded. The corrected bound is
   defined over positions.
2. **Invalid validity criterion.** The 100-"comparable position" floor counted
   only the union of observed *variant* positions, which is not a measure of
   genomic information: two genuinely identical isolates have a tiny union and
   would be scored as uninformative. Validity is now judged by genome-level
   callability (`TB_COVERAGE`, `TB_DEPTH`).
3. **The 235 isolates with no `VARIANTS` rows were treated as reference-identical.**
   They are not: their genome quality is high (coverage >=97.6%, median depth
   77.8x), they span lineages 1-4 (a lineage-2 genome cannot differ from the
   lineage-4 H37Rv reference by zero SNPs), and 120 of them still carry rows in
   `EFFECTS`. Their variant data is missing. They are now excluded from the
   relatedness search.
4. **Indels were discarded.** Only a count was kept, so the reported
   `indels_inside_rpoB = 0` was an artifact. rpoB indels do exist: 278 records,
   75 distinct, several inside the RRDR.

Numbers in these files should be cited only as the superseded run.
