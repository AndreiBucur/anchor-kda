# Research timeline

Read this first when choosing an experiment. The [ledger](ledger.jsonl) records individual runs, [knowledge notes](knowledge.md) preserve technical details, and the [paper index](../paper/README.md) links to the studies. The [prior-work review](../paper/FEEDBACK_PRIOR_WORK.md) tracks overlap with published work. The original [progress page](PROGRESS.md) is a historical snapshot. Earlier dates below are the dates work entered the repository. Later dates follow the lab records. A date can cover several sessions.

**Current priority.** Improve Kimi KDA. [Evidence review](../paper/KDA_EVIDENCE.md) covers the quality gain, training feedback, costs and remaining limits. The repair and replay branch is archived. The $25 experiment remains on hold.

**Reading the numbers.** The original four-task scores and accuracies go up when models improve. Prediction loss in bits per byte (bpb) goes down. A seed is a repeat with a different random start and training examples. Context length, evaluation data and training budgets differ across studies. Only compare numbers from a matched test. In particular, a 16K context result and a 1K result may score different text.

## 7–8 December 2026 · Early tests and failure modes

| Study | Finding | What we learned |
|---|---|---|
| 7–8 Dec · [Locked references](pareto.md) | On 7 Dec development scores were 0.3814 for the Transformer and 0.5049 for JEPA. The 8 Dec sealed scores were 0.3627 and 0.5067 respectively. | These are short, synthetic tasks under a strict time limit. They cannot establish performance on general language or computer use. |
| 8 Dec · [Four original approaches and NEXUS-2.2](knowledge.md) | The four approaches tested key storage, adaptive computation, algebraic state updates and surprise-gated writes. NEXUS-2.2 reached 0.8116 sealed with 98,466 parameters. | Fast access to the current memory slot helped on regular inputs. The following test exposed a dependency on formatting. |
| 8 Dec · [Random spacing and stronger controls](../rung1/REPORT.md) | With extra tokens between instructions, NEXUS-2.2 recall fell from 0.983 to 0.320. A stronger Transformer also matched its bug-patching result. | Keep irregular spacing and current baselines in future synthetic tests. The original score overstates generalization. |
| 8 Dec · [NEXUS-3 and fixed memory capacity](../rung1/REPORT.md) | Learning when to retain a key improved composite-key recall. Performance fell sharply between 128 and 256 keys. On the small Python patch test the 3:1 hybrid scored 0.850 versus roughly 0.31–0.33 for pure recurrent models. | Occasional full attention helped exact access. The hybrid still uses memory that grows with context. |
| 8 Dec · [NEXUS-4 convergence](../rung1/test6_mps_convergence_results.json) and [component tests](../rung15/phase1_ablation_results.json) | At 8.19M Python tokens, 1K loss was 1.6245 versus 1.6581 for the GDN hybrid. The key latch alone beat adding torus constraints on the patch test, 0.800 versus 0.493. | A useful synthetic constraint can hurt real text. Local syntax and global access both warranted testing. |
| 8 Dec · [Debugging and retrieval](../rung15/gate_ab_results.json) | NEXUS-4 and GDN hybrids solved the two-bug terminal task in this test, while the Transformer scored zero. All four models scored only 6.25% on the 14-module retrieval test. | A perfect score on this small debugging environment gave little information about repository-wide retrieval. |
| 8 Dec · [Training recipe](../rung15/test_muon_ablation_results.json) and [depth](../rung15/phase3_scale_and_pretrained_results.json) | Muon with AdamW accelerated early learning in the local tests. The eight-layer latch hybrid reached 1.5898 at 4K versus 1.7520 for the GDN hybrid. | Reuse the optimizer implementation, but test a second recipe for generality. Runtime and sample efficiency differ. |
| 8 Dec · [NEXUS-5 variant search](../rung15/nexus5_arena_results.json) and [KDA comparison](../rung15/sota_architectures_results.json) | Value reuse, multiple key paths and bounded novelty improved the local model. The new KDA reference beat the scalar NEXUS-5 at the 128-token training length. | The baseline changed the research direction toward KDA. Several components still changed together. |

## 9–12 December 2026 · Moving from small models to the paper

| Study | Finding | What we learned |
|---|---|---|
| 9 Dec · [NEXUS-6 alternatives](../rung15/nexus6_arena_results.json) and [A100 tests](../rung2_gpu/showdown_8l_cuda_results.json) | Momentum and test-time variants made small 1K gains at four layers. The rotation variant lost. At eight layers NEXUS-5-KDA reached 1.596 versus 1.682 at 4K, but repository recall was only 12.5%. | Lower average loss did not establish reliable recall. |
| 9 Dec · [NEXUS-5-KDA components](../rung15/ablation_nexus5_kda_results.json) and [NEXUS-7 components](../rung15/ablation_nexus7_kda_results.json) | In separate 2.3M screens, the older value-only variant barely changed 2K loss (1.9813 to 1.9818). A token-gated addition in the later test reduced 4K loss from 2.2141 to 2.1881. | The variants, references and horizons differ. Keep the two results separate. The 50-step chunk-size trial was a speed check alongside 300-step models. |
| 9 Dec · [First 68M run](../rung2_gpu/plan1_58m_results.json) and [simplified rematch](../rung2_gpu/rematch_68m_results.json) | NEXUS-5-KDA lost at 1K and 4K and ran slower. The initial GDN implementation produced nonfinite values. NEXUS-7-Clean reached 0.9343 versus 0.9595 on 8K code in the rematch. | Drop the costly latch bundle for this scale. The early long-context evaluation was small. Later GDN runs used bounded decay and a stable output gate. |
| 11 Dec · [40M-token component and rate tests](../rung2_gpu/stage2_ablation_results.json) and [no expanded rate](../rung2_gpu/stage2_nohh_results.json) | At 16K code the sequence was 0.8200 baseline, 0.8385 wider write rate alone, 0.7682 adding value reuse, 0.7469 adding position scaling. The model without the wider rate reached 0.7460. The best tested baseline learning rate was at the sweep boundary. | The wider write range alone hurt here. State tracking improved in a short probe but later results weakened the claim. The narrow rate sweep does not prove optimal tuning. |
| 11 Dec · [68M at 1B tokens](../rung2_gpu/stage3_chinchilla_results.json) | Both seeds favored the bundle later named AnchorKDA. Mean 16K code loss was 0.5801 versus 0.6589 for local KDA. The estimated 16K state was 48.6 MiB for both versus 576 MiB for the tested full Transformer. The full Transformer trained faster. | The memory saving comes from the hybrid. HellaSwag was mixed. The post-training state-tracking probe remained near chance and long-range copying was weak. |
| 11 Dec · [20M and 164M scale points and AdamW](../rung2_gpu/stage4_scaling_results.json) | The bundle lowered 16K code loss from 0.8621 to 0.7203 at 20M and 0.5729 to 0.5304 at 164M. A 68M AdamW run also improved. | Each additional size used one seed and a different token budget. This is evidence across tested sizes, with insufficient controls for a scaling law. |
| 11–12 Dec · [Retrieval and speed limits](../paper/anchor_kda.tex) | At 16K the two 68M AnchorKDA seeds copied the target exactly in 0% and 3.3% of trials. At 164M the original KDA did better on 1K overwrite accuracy (23.3% versus 13.3%). In the short single-example decoding test, AnchorKDA ran slower than local KDA. | Training speed, memory use, decoding speed and exact retrieval are different measures. Keep these counterexamples in the paper. |
| 12 Dec · [AnchorGDN transfer](../rung2_gpu/stage5_qwen_anchor_results.json) | The 1B-token GDN comparison improved from 0.8194 to 0.6979 at 16K code across separate hosts. A same-host 80M-token pair improved on all seven reported horizons. | The bundle transferred. The cause could include attention scaling, initial values or training feedback. |
| 12 Dec · [Checkpoint audit](../paper/paired_controls.json) and [paper results](../paper/README.md) | Replacing learned scaling with a common fixed rule shrank the 164M gap on identical 16K code targets to 0.01365 bpb, with an interval spanning zero. An old gate shuffle leaked future information and was discarded. Causal replacements increased loss. | Report fixed scaling and identical targets. A trained model's dependence on a gate cannot tell us whether it needed that gate during training. |
| 12 Dec · [Full LAMBADA and context tests](../paper/PREFLIGHT.md) | Full LAMBADA accuracy rose 14.87% to 17.76% at 68M and 19.12% to 22.12% at 164M. Earlier mentions accounted for 145/149 and 151/155 extra correct answers. Swapping names did not give consistent evidence across scales. | Repeated words and unrelated prefixes can affect scores. Keep reasoning, recall and robustness claims separate. |

## 12–13 December 2026 · Testing why the shortcut helps

The **connection** lets deeper layers reuse information from the first layer when predicting. **Direct feedback** is the extra route along which mistakes can change that first layer during training. Blocking this route leaves the connection usable for prediction.

| Study | Finding | Decision |
|---|---|---|
| 12 Dec · [Matched 40M pilot](../paper/PILOT_40M.md) | In two 68M seeds the signed connection saved 0.01614 and 0.01601 bpb. Blocking direct feedback removed roughly 70–74% of the gain. A static gate recovered an inconsistent share. Estimated GPU cost $1.26. | Follow up at a later age on fresh evaluation IDs. The 70–74% figure applies only to the pilot. |
| 13 Dec · [200M continuation and 16 switches](../paper/RESULTS_200M.md) | Loss fell 1.47% on average. Blocking direct feedback left loss near baseline. Restoring direction at the ordinary strength beat restoring strength alone across two seeds at 40M and 195M. Static gates retained 56–66% of the gain. Estimated GPU cost $5.21. | Strongest evidence for the direct path in this KDA hybrid. Direction did not clearly beat full restoration. The earlier interference and distant-recall findings did not replicate consistently. |
| 13 Dec · [Transfer study](../paper/TRANSFER_RESULTS.md) | Across two small models, two recipes and three seeds, the learned connection improved over baseline 5/12 times and a training-only route 4/12. With Muon, direct feedback from the start lost to blocking 6/6. Late direction looked promising in GDN. | A connection can help predictions while its extra feedback hurts training. No general upgrade established. |
| 13 Dec · [Timing study](../paper/TIMING_RESULTS.md) | On six fresh seeds and new documents, late direction beat the original 5/6 and blocking 3/6. Adaptive direction lost to blocking 6/6. Neither primary interval cleared zero. | The timing proposal failed its scale-up rule. Early and late clipping differed. Avoid repeating a timing sweep on this setup. |
| 13 Dec · [Matched forgetting rules](../paper/DECAY_RESULTS.md) | Two 550,140-parameter models, six new seeds, 60 arms. Restoring full feedback late helped 3/6 seeds in each. Channel minus scalar benefit was −0.001408 bpb, 95% interval [−0.008903, +0.006088]. With scalar decay, feedback from initialization hurt Python 6/6. | Forgetting granularity alone did not explain the KDA result. The Python finding is exploratory. Clipping affected 92–97% of late updates here and none of the earlier 68M switch updates. Test that difference before scaling. |

## 13 December 2026 · How feedback affects later reliance

[Companion paper](../output/pdf/feedback_and_value_reuse.pdf) · [Study record and reproduction](../paper/ROUTE_RESULTS.md) · [All contrasts](../paper/ROUTE_TABLES.md)

| Study | Finding | Decision |
|---|---|---|
| 13 Dec · 36 scalar training runs on six fresh seeds | Disabling clipping changed the feedback benefit by +0.00528 bpb [−0.04514, +0.05570]. Only 2/6 improved. Both policies gave feedback 3/6 wins. | The earlier six losses did not recur. Treat clipping as unresolved. Six initial attempts were discarded after a weight mismatch. Two interrupted traces were replayed exactly. |
| 13 Dec · 68M model screen and separate confirmation documents | With both shortcuts intact, training with feedback saved 0.01624 bpb at 200M. Removing the shortcut cost 0.17608 more [0.15666, 0.19793] after feedback. Both seeds and both domains agreed. At half strength the excess cost was only 0.00694. | Dependence on a learned path and benefit from training it are distinct. These are two training pairs. The 40M and 200M checkpoints share training histories. |
| 13 Dec · Archive overlap audit | Five screening windows and twelve confirmation windows matched the training archive exactly despite distinct IDs. Excluding them left a 0.17347 bpb excess confirmation penalty. | Check complete windows before future evaluation. Reserve IDs beyond the [manifest](../paper/route_manifest.json). |
| 13 Dec · Direction and strength controls | Keeping mixed direction across eight recipients cost 0.01105 bpb versus 0.47867 for keeping length under full feedback. Equal-distance angular edits at the final recipient hurt slightly more on both 200M seeds, with mean gap +0.00078 [−0.00084, +0.00262]. | Avoid a universal direction claim. Seek independent training replication before a larger run. The whole cycle cost $0 in GPU rentals. |

## 13 December 2026 · What the shortcut carries and how reliably it helps

[Expanded paper](../output/pdf/feedback_and_value_reuse_expanded.pdf) · [Study record](../paper/REUSE_RESULTS.md) · [Supplementary tables](../paper/REUSE_TABLES.md)

| Study | Finding | Decision |
|---|---|---|
| 13 Dec · 48 matched small KDA hybrid runs | Direct feedback increased reliance on 8/8 starts. Intact loss improved over blocking on 6/8 with an interval spanning zero. Full training beat the ungated original on 7/8. | Distinguish the effect of feedback from the effect of adding the connection. |
| 13 Dec · Source dropout | The penalty shrank by 0.00919 bpb, of which 0.00912 came from worse intact loss. The saving after removal was uncertain. | Reject this 25% schedule. Never measure robustness by a smaller penalty alone. |
| 13 Dec · 68M recipient groups | Deleting the final four destinations cost about 9× as much as the first four in both full checkpoints. The excess early/late interaction was +0.02613 bpb. | Test depth placement separately from gate magnitude. These edits reuse the two old training pairs. |
| 13 Dec · Four-position source | The current token alone in the copy added 0.000264 bpb, compared with 0.49968 for previous positions alone. The edit sizes differed sharply. The gap was uncertain after matching distance. | The gate and ordinary model still have context. Check the current-token initialization bias. No long-memory claim. |
| 13 Dec · 24 additional KDA training runs | Constant 0.75 attenuation lost its apparent advantage on eight further starts. Full beat the original on 8/8 by 0.01343 bpb on average. | Keep ordinary full feedback as a reference. A third 68M pair has a [tested local setup](../paper/REPLICA_DESIGN.md) and no GPU result. |

## 13 December 2026 · Simpler source and fewer recipients

[Design](../paper/LOCAL_DESIGN.md) · [Second-panel check](../paper/CURRENT_CHECK.md) · [Results](../paper/REUSE_RESULTS.md) · Offline audit package (build locally via `python3 paper/reviewer_package.py`)

- **24 additional fits on the first panel.** Retaining only the current token in the shared copy, sending it only to the last recurrent layer, and combining both restrictions each met the paired criteria against full training and the ungated reference. None clearly beat full training. The first-layer convolution on the ordinary path remained active.
- **Eight additional fits on the second panel.** Current-only reuse beat the ungated model in 7/8 starts after 8/8 on the first panel. Its second-panel saving was 0.010485 bpb [0.002355, 0.018614]. Cost relative to full was 0.002946 [−0.001784, +0.007675], within the 0.010 bound. The original and full reference outcomes were known before this check. These 32 fits reuse earlier starts. They add no new training seeds.
- **Decision.** Keep current-only reuse as a candidate. No measured speed or superiority claim. Independent confirmation at the 68M scale is still outstanding. Preserve the existing small panels and avoid repeating them as fresh evidence.

## 13 December 2026 · Does a fixed token code suffice?

[Protocol](../paper/CODEBOOK_DESIGN.md) · [Results and controls](../paper/CODEBOOK_RESULTS.md) · [Paper, p. 10](../output/pdf/feedback_and_value_reuse_expanded.pdf)

- **24 fits, first panel.** Frozen per-byte codes versus one shared vector gave +0.000035 bpb [−0.008763, +0.008833]. Token identity remains unresolved. Only blocking direct feedback while allowing ordinary source learning met the joint rule.
- **Eight fits, second panel.** Blocking fell from 8/8 to 4/8 wins over ungated and failed both bounds. Live beat blocked in 7/8 starts on each panel. The paired mean advantage was uncertain in both.
- **Exploratory result.** Direct feedback increased the current-token copy’s deletion cost in 8/8 and 7/8 starts. Keep live as a candidate. Reuse these 32 fits for analysis. They share the earlier 16 starts and add no large-model evidence.

## 13 December 2026 · Does the shortcut change the next predicted token?

[Design](../paper/CHOICE_DESIGN.md) · [Time comparison](../paper/CHOICE_TIME.md) · [Results and controls](../paper/CHOICE_RESULTS.md) · [Full tables](../paper/CHOICE_TABLES.md)

- **36 local evaluations of archived 68M models.** On 180 filtered windows, the extra accuracy drop after deleting the shortcut with direct feedback was 3.47 points [2.98, 3.99]. The intact advantage was 0.39 points. Most of the excess came from losing additional correct predictions. Conditional probability on unchanged wrong answers fell in both models.
- **Failed growth prediction.** On 91 other windows the extra drop was 3.16 points at 40M and 3.82 at 200M training tokens. Growth was uncertain at +0.66 [−0.08, +1.40]. Seed 137 barely changed. Repeated checkpoints are correlated.
- **Interpretation.** Using the average endpoint logits accounts for 63% of the full model’s loss curvature. The true half-strength model still beat the midpoint. Use both choice changes and probability loss when testing new training pairs. The new data add no independent training seeds.

## 13 December 2026 · Can we choose which recipient relies on the shortcut?

[Primary design](../paper/STEER_DESIGN.md) · [Matched-access control](../paper/STEER_CONTROL.md) · [Follow-up](../paper/STEER_REPEAT.md) · [Results and bounds](../paper/STEER_RESULTS.md)

- **48 small-model fits on eight new starts.** Selective feedback did not reliably move dependence in both directions. Penalizing the opposite gate reversed which site mattered more, but both upper quality bounds exceeded 0.010 bpb. The favored site did not reliably gain influence versus full feedback.
- **24 additional fits on eight other starts.** Both penalty shifts repeated on 8/8. Only favoring early met 0.010 on the second panel. Under matched access neither site showed selective adaptation on either panel. Favoring late reduced the relative removal penalty without clear absolute improvement after removing both connections.
- **Decision.** This is evidence of suppression. Preserve ordinary full training as a reference. Avoid scaling the current penalty, repeating the two partial gradient paths or claiming that knowledge moved between layers.

## 13 December 2026 · Teaching the surviving connection

[Design](../paper/REPAIR_DESIGN.md) · [Specificity check](../paper/REPAIR_SPECIFICITY.md) · [Ordinary adaptation control](../paper/REPAIR_PRACTICE.md) · [Results](../paper/REPAIR_RESULTS.md) · [Tables](../paper/REPAIR_TABLES.md)

- **Sixteen small teachers.** Eight replays exactly matched the steering archive and eight used new starts. Each supplied six repairs. The ordinary adaptation control replayed the same 16 teachers and added two fits each. In total 160 logged fits, 16 underlying teachers, two previously used evaluation panels and no cloud spend.
- **Prediction and imitation separated.** On each teacher in both directions, imitating the original model reduced divergence, while the same adapter trained on true labels predicted held-out bytes better than imitation. Only one of four group and site combinations passed the partial repair rule. None supported full replacement.
- **Matched training.** Ordinary adaptation delivered 72–92% of the mean saving under damage across the four comparisons (ratios of group means). Practicing with one input missing improved prediction under damage in 30 of 32 pairs. Only the late survivor on fresh starts had a positive lower bound for that advantage. In both directions on every teacher, the practice advantage was greater under damage than after restoration. Despite that consistent direction, all four intervals for the mean interaction crossed zero. No setting met the joint rule. A consistent sign and an uncertain mean size can coexist when a few starts have much larger effects.
- **Decision.** Keep the ordinary-adaptation control. Avoid scaling the current imitation method. A new test should compare both objectives at a later point in training, where ordinary updates may offer less improvement. Keep the 68M feedback replication separate from this question.

## 13 December 2026 · Does training longer change recovery?

[Recorded comparison](../paper/REPAIR_AGE_DESIGN.md) · [Results](../paper/REPAIR_AGE_RESULTS.md) · [Domain, site and start effects](../paper/REPAIR_AGE_TABLES.md) · [Manuscript, p. 19](../output/pdf/feedback_and_value_reuse_expanded.pdf)

- **Eight continued trajectories and 48 adapter fits.** All reproduced the original step-240 teachers, then continued to 960 steps. We averaged both sites within each start. The teachers, evaluation windows and first 64 adaptation batches are shared with the earlier second group. No cloud spend.
- **Primary test.** Ordinary gains showed no clear decline as the models improved. Removing one input raised average loss by 0.01214 bits per byte at step 240 and by 0.02948 at step 960, a factor of 2.43.
- **Secondary evidence.** At step 960, practicing with the input missing saved an extra 0.00293 bits per byte. After restoration it trailed ordinary training by 0.00103. Label repair still left a gap of 0.01663 to the intact teacher.
- **Decision.** Keep the ordinary update as a control. The next useful comparison is to repeat the two label adaptations on the saved later models using recent versus early training batches. That can test whether example age changes the remaining gap without retraining teachers. Use the saved models and `paper.repair_age.load_checkpoint` for further evaluations.

## 13 December 2026 · Does replaying recent examples improve repair?

[Design](../paper/REPLAY_DESIGN.md) · [Results and controls](../paper/REPLAY_RESULTS.md) · [Tables](../paper/REPLAY_TABLES.md) · [Paper, pp. 20–21](../output/pdf/feedback_and_value_reuse_expanded.pdf)

- **96 matrix fits and 16 frozen checks on eight saved trajectories.** Same evaluation panel and earlier first-block results. Every new fit replayed 64 already-seen batches on one of two saved checkpoints. No new teachers, evaluation panels or cloud charges.
- **Main test.** At step 960, all eight models recovered less with the last 64 batches than with the first 64. The mean loss saving fell by 0.00128 bits per byte, about 10% of the original repair gain.
- **Same texts at two training times.** Ordinary training also lost ground. With the texts fixed across checkpoints, the change in relative repair benefit was close to zero and its interval included both signs.
- **Identical-text check.** At step 960 the model that saw a recent block had a 0.287774 bpb advantage over its peers on that block, compared with 0.000955 on the first block. The peers’ own average loss was slightly higher on recent blocks, by 0.006592. Across checkpoints, the relative advantage on the same batches 177–240 versus 1–64 fell by 0.105974 bpb. Omitting any one trajectory kept that drop between 0.102333 and 0.109744. The strong change in prediction on previously seen examples had no clear counterpart in the relative repair savings on held-out text.
- **Decision.** To separate content from timing, counterbalance which of two matched blocks occurs last during training, starting from the same saved weights. Keep the ordinary-training comparison. Do not select replay examples by age alone on this evidence.

## 14 December 2026 · Return to Kimi KDA

[Decision and measurements](../paper/KDA_EVIDENCE.md) · [Audit script](../paper/kda_evidence.py)

- Rechecked five existing GPU pairs across seven evaluation settings each. AnchorKDA had lower next-token loss in all 35 measurements. The paired 68M runs averaged 12.0% lower 16K code loss and 0.9% slower training at 1B tokens. The short 16K decode check was 10.2% slower.
- The matched 200M-token analysis reproduced exactly. Five saved checkpoint hashes and 118 numeric spot checks passed. This was an audit, with no new training or independent replication.
- Folded the matched-initialization 200M direct-gradient study (§8) and inference-only decode study (§10, [decode_bench.json](../paper/decode_bench.json), [`fast_decode.py`](../fast_decode.py)) into `paper/anchor_kda.tex` and expanded `paper/verify_tables.py` to 218 numeric checks. On saved 68M/164M checkpoints (Apple M1 MPS FP16; FP32 parity `≤ 2.10e-5`, 8/8 argmax match), symmetric `fused_0byte` closed AnchorKDA's eager 68M decode gap across 1K–16K (`52.07/31.50/20.79/11.21` vs Kimi-KDA `52.49/30.94/20.57/10.98 tok/s`) with 0 extra state bytes, and exact scalar-factored QK-Norm MLA absorption (`fused_absorbed`, +3.0% FP16 state at 16K) reached `36.40` (68M) and `25.44 tok/s` (164M) at 16K (`4.2×–5.8×` over eager). Warm batched CUDA serving remains open.
- The earlier proposal to reorder replay batches is parked. Prioritize improvements to intact KDA and CUDA serving validation before considering further scaling.

## 15 December 2026 · Option B: 3-Seed 200M Study, Negative Gate-Sign Proof & RTX 4090 Batched Serving

[Audit & tables](../paper/option_b_results.json) · [CUDA decode](../paper/decode_bench_cuda.json) · [Paper v5](../paper/anchor_kda.pdf) · One Secure Cloud RTX 4090 pod (`$0.89/hr`, **$5.05 total**, pod terminated cleanly, 0 skipped arms).

- **NVIDIA RTX 4090 `bf16` decode benchmark (`B=1, 8, 16`, 1K–16K, all 4 saved checkpoints):** `FastKDADecoder` preserved exact predictions (`≤ 2.77e-5` FP32 logit error, `8/8` argmax). `fused_0byte` eliminated AnchorKDA's eager overhead at 0 extra state bytes (`164M B=1 16K`: `138.0 → 171.4 tok/s`, `+24.2%`). `fused_absorbed` (`+3.0%` state) sustained flat batched (`B=16`) 16K throughput of **`2,830.4 tok/s`** at 164M (**`5.14×`** over eager `550.3 tok/s`, within `0.3%` of Kimi-KDA's `2,839.2 tok/s`) and **`3,263.2 tok/s`** at 68M (**`2.93×`** over eager).
- **Complete 3-seed × 5-arm matched-init 200M table (`seeds 42, 137, 2026`, exact `hold200`):** Baseline `1.01156` → Detached `stopgrad` `1.01281` (`3/3` worse than baseline) → Static signed `1.00200` (`61.8%` of gain) → Non-negative `half_tanh` `1.00005` (`74.4%` of gain) → **Signed dynamic `tanh` `0.99609`** (`-1.53%`, `3/3` seeds and `6/6` seed×domain pairs).
- **Negative gate signs matter in KDA (contrasting SATFormer's Transformer finding):** Signed `tanh` beat non-negative `half_tanh` on **all 3 seeds** (`−0.00385`, `−0.00432`, `−0.00371` bpb; all 95% CIs exclude zero) because KDA layers predominantly learn negative gate signs (`58.6%–70.7%` negative for dynamic, `98.4%–100%` negative for static). At 40M tokens (`seeds 42, 137`), SATFormer's unbounded ReLU (`rectified`) matched `half_tanh` (`1.17005` vs `1.17084`) and trailed signed `tanh` (`1.16338`) by `−0.00667` bpb on both seeds, ruling out `[0,1]` saturation.
- **Decision:** Folded all Option B results into Paper v5 (`anchor_kda.tex` / `anchor_kda.pdf`), expanded `verify_tables.py` to 265 numeric checks, and packaged the arXiv submission tarball (`paper/arxiv_anchor_kda.tar.gz`).

## 17 December 2026 · External Review Audit, Overlap Sensitivity & CI Hardening ($0)

[Overlap audit](../paper/overlap_audit.py) · [Audit JSON](../paper/overlap_audit.json) · [Paper](../paper/anchor_kda.pdf) · [CI](../.github/workflows/ci.yml) · `$0` cloud spend (local CPU verification on existing artifacts).

- **Exact train/validation overlap audit (`paper/overlap_audit.json`):** Scanning stride-64 129-token windows against the 1.01B-token `train.bin` found `16/144` (`11.1%`) Python and `1/96` (`1.0%`) confirmation English matches in the companion route panels, `82/256` (`32.0%`) Python and `2/256` (`0.8%`) English scored-target matches in `hold200` (`113/256` and `4/256` across full 1,025-token windows), and `3/10` Code (`0/10` English) matches in Tier A final-512 targets. Dropping all overlapping `hold200` windows preserved every Table 10 ranking and slightly enlarged the relative signed-vs-baseline gain (`1.05048 → 1.03415`, `-0.01632 bpb`, `-1.55%`, `3/3` seed cluster-bootstrap CIs excluding zero; `static` `63.1%`; `half_tanh` `72.9%`, Signed beats `half_tanh` by `-0.00443 bpb` on `3/3` seeds; `detached` `+0.00067 bpb`, `-4.1%` share). On clean Tier A 16K Code (7 spans), 68M common-fixed stayed steady (`-0.0352` vs `-0.0365`) while 164M narrowed to `-0.0002 bpb` (consistent with its CI already crossing zero).
- **Tighter 16K framing, M1 MPS fix, and SWLA citation:** Disclosed Tier A boundary counts (`3/10` single-doc Code, `1/10` English, `4/10` English with zero extra same-doc context) and 4K single-document prefix results (`paper/preflight_prefix.json`) in §7.1; corrected the false "small-context absorption overhead" diagnosis on M1 164M 1K (`[8.52, 5.20, 29.12]` macOS throttling variance vs RTX 4090 `+23.5%` speedup) in §10 and `EXPLAINER.md`; cited Liu, He, & Qiu (2026, `arXiv:2610.10114`) on SWLA + NoPE log-scaling in §2 and §11.
- **CI & anti-cheat hardening:** Upgraded `tests/test_anti_cheat.py` with real autoregressive causality, zero-init `v_0` step-0 identity, seed-determinism, and MD5 split checks; added `tests/test_overlap_audit.py`; expanded `.github/workflows/ci.yml` to run full `pytest -v tests/`, `paper/verify_feedback.py`, `paper/overlap_audit.py --verify`, and `git diff --exit-code paper/paired_controls.json`, and expanded `paper/verify_tables.py` to 292 numeric checks.

## 18 December 2026 · Colab L4 Study: Zero-Overlap Single-Doc 16K, SWLA+Log-N, Zero-Shot Suite, 15-Checkpoint $v_0$ Audit & Clean 2×2 Factorial (`22.5` Colab Compute Units, `$0` RunPod)

[SWLA NIAH](../paper/swla_niah.json) · [Zero-Shot](../paper/zeroshot_eval.json) · [Clean Single-Doc 16K](../paper/clean_single_doc_68m_164m.json) · [200M $v_0$ Mechanism](../paper/v0_mechanism_200m.json) · [Clean 2×2 Factorial](../paper/factorial_2x2_200m.json) · [Paper](../paper/anchor_kda.pdf) · Ran on NVIDIA L4 (`~22.5` Colab compute units total).

- **Standardized zero-shot suite (`paper/zeroshot_eval.json`):** AnchorKDA cuts out-of-distribution WikiText-103 perplexity by `-5.45%` (`63.75 → 60.28`, 68M) and `-5.41%` (`48.70 → 46.07`, 164M), significantly raises 68M PIQA (`+2.45 pp`, `p=0.0048`) and standard-prompt HellaSwag 2K (`+2.45 pp`, `p=0.0014`) with positive 164M trends (`+0.60 / +0.95 pp`), and ties statistically on ARC-Easy and near-chance WinoGrande.
- **Zero-overlap pure single-document 1K–16K + 16K foreign-prefix (`paper/clean_single_doc_68m_164m.json`):** Filtered `23/42` long Python files and `1/26` English articles matching any 129-token slice in `train.bin`, yielding `19` Python + `20` English pure single documents (`0` `<|endoftext|>`, pool SHA-256 `9d713fb17c0e`). Under common fixed Log-N at 16K, AnchorKDA beats Kimi-KDA across all 4 scale×domain cells (`-0.05935 / -0.03703 bpb` at 68M; `-0.01699 / -0.03821 bpb` at 164M), with `+0.195–0.326 bpb` real-vs-foreign 16K document utilization.
- **Training-free SWLA + Fixed Log-N NIAH (`paper/swla_niah.json`):** Empirically validates and refines Liu et al. (`arXiv:2610.10114`): on NoPE-trained Kimi-KDA, `swla_only` stays `0.0%` at 8K–16K while `swla_fixed_logn` rescues 16K retrieval from `0.0%` (`11.36–11.72` NLL) to `5.6%` (`5.46` NLL, 68M) and `14.4%` (`5.29` NLL, exceeding 1K `12.2% / 5.60`, 164M). On learned-Log-N AnchorKDA, fixed replacement degrades 1K (`51.1% → 27.8%` at 68M; `14.4% → 1.1%` at 164M), blocking 164M exact-match recovery despite cutting 16K NLL by `-2.72` nats.
- **15-checkpoint 3-seed $v_0$ mechanism audit (`paper/v0_mechanism_200m.json`):** On 32 zero-overlap `hold200` windows, direct backward feedback boosts layer-0 Roy–Vetterli effective rank strictly monotonically with Table 10 loss on `3/3` seeds (`25.71 → 33.49`, `+30.3%`) and cuts token anisotropy by `-33.2%` (`0.3958 → 0.2642`), while deeper KDA layers show negative token-level `corr(g_t, cos(v_raw, v0)) = -0.155` and cross-term `-0.152` (online redundancy cancellation).
- **Clean 2×2 matched-init factorial (`paper/factorial_2x2_200m.json`, `B01, B13, B02, B16`, seed 42, 200M tokens, 4/4 exact SHA-256 parity):** At 1K, `v_0` (`90.7%`) and Log-N (`9.3%`) add linearly (interaction `+0.000002`). At 16K on pure zero-overlap single documents, `B01 + fixed Log-N` beats trained `B13` Log-N-only (`-0.0211 / -0.0284 bpb`), and **`B02` (`v_0`-only) + training-free fixed Log-N** achieves the best overall 16K loss (`0.6783` Code / `1.5022` Eng), edging out trained `B16` (`0.6859 / 1.5108`) without any 1K calibration mismatch.
- **Decision:** Folded all 5 studies + real batched CUDA peak VRAM (`-25.5%`) into `paper/anchor_kda.tex` / `paper/anchor_kda.pdf` (24 pages, 0 overfull boxes) and expanded `paper/verify_tables.py` to 632 programmatic checks. Clean practical recommendation locked: *train with signed `v_0` alone, keep sparse NoPE MLA unscaled in pretraining, and apply training-free fixed Log-N (+ SWLA for retrieval) at inference.*

## Before running a new experiment

1. Search this timeline, the [knowledge notes](knowledge.md), and the [ledger](ledger.jsonl) by model, hypothesis and intervention. Older scale studies are stored in the linked result files and may lack individual ledger entries. Ledger entries include diagnostics, branches and overhead. Their count is not a count of independent studies.
2. Check the [literature review](../paper/FEEDBACK_PRIOR_WORK.md). Value reuse, signed gates, gradient alignment and channel-specific forgetting all have precedents. Distinguish feedback across depth from feedback through sequence positions.
3. Identify which decision new data could change. Reuse an existing checkpoint and evaluation when testing code or reproducing a result. For confirmation, state which seeds or documents are fresh. The matched forgetting study used new seeds and reused the timing study’s evaluation documents. Separate intentional replication from parameter searches.
4. After a study, add its date, evidence link, sample size, result, failed predictions and decision here. Keep prior conclusions visible and add corrections alongside them. Record the individual runs in the ledger, update the knowledge notes and regenerate the leaderboard. Move the ledger checkpoint below to the last reviewed tag. The boot check flags later entries.

### Questions already addressed

- **Can we claim superior long-term memory?** The jitter, capacity and distant-recall tests give reasons for caution. Separate useful context from sensitivity to unrelated text.
- **Did the expanded write rate alone cause the 68M language-model gain?** It hurt long-context loss in the short ablation. Keep write strength separate from memory decay and gradient size.
- **Does a gate matter at prediction time?** Substitution on trained checkpoints increased loss. To assess the benefit of learning the gate, use the matched static and blocked training controls.
- **Should we repeat the training-only, delayed or gradient-agreement screens?** No unchanged repeat is indicated. The sign rule lost to blocking 6/6 in the timing study. Revisit only with a new mechanism, different regime or independent replication target.
- **Can a general method be claimed?** The earlier KDA effect is credible within its experiment. A reproducible advantage across architectures and budgets remains open.

<!-- ledger-through: replay_content_4861_960 -->
