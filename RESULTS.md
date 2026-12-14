# 3. Results

---

## 3.1 Evaluation setting

We trained DriverJinn on the three gene interaction networks released with HGDC [4]: GGNet, PathNet and PPNet. For each network we varied the Schur elimination strategy (random, priority-ordered or coarsening) and the elimination ratio ρ (0.1 or 0.2), giving 18 configurations in total. Every configuration was evaluated on HGDC's released 5-fold cross-validation splits (repeat 0), so that our results can be compared directly with methods benchmarked on the same partitions.

Training and test genes were drawn only from HGDC's labelled set, which contains 796 drivers and 2,187 non-drivers overall; of these, 1,809 genes are present in GGNet (708 drivers), 1,299 in PathNet (598) and 1,742 in PPNet (716). Within each training fold, a stratified 15% of genes was held out for early stopping, and each test fold was scored exactly once. Drivers make up 39% of the test genes on GGNet, 46% on PathNet and 41% on PPNet. A random ranking therefore has an expected AUROC of 0.50, and an expected AUPRC and Precision@K equal to that network's driver share.

We report test-fold AUROC, AUPRC (computed as average precision), NDCG@50 and Precision@50 as mean ± SD over the five folds. Because the test sets contain only labelled genes, top-of-list metrics are high in absolute terms and should not be compared with values computed over the full gene universe. Unless stated otherwise, figures show GGNet with random elimination at ρ = 0.2 as the reference configuration. The Abstract reports ranges over all 18 configurations.

To test whether attention patterns and candidate lists are reproducible, we also retrained all 18 configurations a second time with independently tuned hyperparameters (replication run; Methods §2.8). Its mean test AUPRC was within 0.004 of the main run. The replication run is used only to assess reproducibility (§3.5, §3.8 and §3.10.3), and all other results come from the main run.

## 3.2 Predictive performance on held-out test folds

In the reference configuration, DriverJinn achieves a test AUROC of 0.813 ± 0.020 and an AUPRC of 0.751 ± 0.017, compared with 0.50 and 0.39 expected for a random ranking on GGNet (Fig 1a–c). Performance at the top of the list is stronger still: NDCG@50 is 0.890 ± 0.037 and Precision@50 is 0.864 ± 0.043. Training is stable across folds. Inner-validation NDCG@50 plateaus after roughly 250–400 epochs in every fold, and early stopping terminates training between about 600 and 1,000 epochs (Fig 1d; Supplementary Fig S1).

![Fig 1](Downstream/plots/publication/Fig1_performance.png)

**Fig 1. Predictive performance of DriverJinn in the reference configuration (GGNet, random elimination, ρ = 0.2).** (a) ROC curves for the five test folds (grey) and their mean (blue; shaded band, ±1 SD). Dashed line, random ranking. (b) Precision–recall curves, shown as in (a). Dashed line, fraction of drivers among test genes (0.391). (c) Test-fold AUROC, AUPRC (average precision), NDCG@50 and Precision@50. Points are folds, bars mean ± SD, and dotted lines the expected value under a random ranking. (d) Inner-validation NDCG@50 during training. Grey lines are folds, blue the mean, shaded band ±1 SD; curves end at early stopping.

Table 1 summarises all 18 configurations. AUROC ranges from 0.806 to 0.835 and AUPRC from 0.734 to 0.804. The best configuration, PathNet with priority elimination at ρ = 0.2, reaches an AUROC of 0.835 ± 0.021 and an AUPRC of 0.804 ± 0.029.

**Table 1. Test-fold performance of DriverJinn across networks and augmentation settings.** Values are mean ± SD over the five HGDC test folds. Rows are grouped by network and sorted by AUPRC. The best value in each column is shown in bold.

| Network | Strategy | ρ | AUROC | AUPRC | NDCG@50 | P@50 |
|---------|----------|---|-------|-------|---------|------|
| PathNet | priority | 0.2 | **0.835 ± 0.021** | **0.804 ± 0.029** | 0.880 ± 0.045 | 0.852 ± 0.054 |
| PathNet | priority | 0.1 | 0.829 ± 0.019 | 0.795 ± 0.028 | 0.874 ± 0.030 | 0.852 ± 0.023 |
| PathNet | coarsening | 0.1 | 0.829 ± 0.018 | 0.795 ± 0.023 | 0.878 ± 0.035 | 0.852 ± 0.036 |
| PathNet | coarsening | 0.2 | 0.828 ± 0.017 | 0.794 ± 0.027 | 0.873 ± 0.034 | 0.844 ± 0.038 |
| PathNet | random | 0.2 | 0.822 ± 0.018 | 0.781 ± 0.037 | 0.857 ± 0.057 | 0.840 ± 0.060 |
| PathNet | random | 0.1 | 0.822 ± 0.021 | 0.779 ± 0.040 | 0.851 ± 0.064 | 0.824 ± 0.065 |
| PPNet | coarsening | 0.2 | 0.831 ± 0.026 | 0.773 ± 0.044 | 0.878 ± 0.072 | 0.872 ± 0.046 |
| PPNet | priority | 0.2 | 0.830 ± 0.024 | 0.773 ± 0.043 | 0.884 ± 0.069 | **0.880 ± 0.040** |
| PPNet | coarsening | 0.1 | 0.828 ± 0.030 | 0.766 ± 0.052 | 0.860 ± 0.078 | 0.848 ± 0.050 |
| PPNet | random | 0.1 | 0.829 ± 0.026 | 0.762 ± 0.043 | 0.856 ± 0.063 | 0.844 ± 0.046 |
| PPNet | random | 0.2 | 0.828 ± 0.031 | 0.762 ± 0.048 | 0.859 ± 0.065 | 0.836 ± 0.065 |
| PPNet | priority | 0.1 | 0.825 ± 0.032 | 0.757 ± 0.055 | 0.849 ± 0.083 | 0.844 ± 0.052 |
| GGNet | random | 0.1 | 0.813 ± 0.020 | 0.752 ± 0.022 | 0.886 ± 0.031 | 0.856 ± 0.033 |
| GGNet | random | 0.2 | 0.813 ± 0.020 | 0.751 ± 0.017 | 0.890 ± 0.037 | 0.864 ± 0.043 |
| GGNet | priority | 0.1 | 0.812 ± 0.022 | 0.749 ± 0.019 | **0.896 ± 0.031** | 0.872 ± 0.039 |
| GGNet | priority | 0.2 | 0.813 ± 0.021 | 0.749 ± 0.020 | 0.881 ± 0.031 | 0.852 ± 0.030 |
| GGNet | coarsening | 0.2 | 0.814 ± 0.021 | 0.748 ± 0.022 | 0.886 ± 0.029 | 0.860 ± 0.028 |
| GGNet | coarsening | 0.1 | 0.806 ± 0.033 | 0.734 ± 0.043 | 0.855 ± 0.044 | 0.820 ± 0.051 |

We compared DriverJinn with SCIS-CDG [20], HGDC [4] and the baselines benchmarked by HGDC (EMOGI [26], MTGCN [27], ChebNet [70], GCN [69], GAT [24] and an SVM [71]). Every method was retrained on the same HGDC repeat-0 folds, with the same 58 input features and the settings published with each method, and was scored on the same test genes. The re-run reproduced the published results of the two strongest methods: HGDC to within 0.002 of its published AUROC and AUPRC on every network [4], and SCIS-CDG to within 0.006 [20]. The SVM scored well above its published values (AUROC 0.841 against 0.696 on GGNet [4]). This is because we ranked genes by the SVM decision function, whereas the published evaluation used hard 0/1 predictions, which discard the ranking that AUROC and AUPRC measure. To match the published values, AUPRC in this comparison is computed with the trapezoidal rule rather than as average precision, which changes DriverJinn's values by at most 0.002. DriverJinn is represented by random elimination at ρ = 0.2 on every network. We fixed this setting in advance instead of taking the best configuration per network, which would select on the test folds.

SCIS-CDG was the strongest method on all three networks (Table 2). Its AUPRC was 0.807 on GGNet, 0.833 on PPNet and 0.863 on PathNet, and it exceeded DriverJinn's AUPRC in all 15 test folds, by 0.057, 0.072 and 0.084 on average. HGDC and the SVM ranked second and third on GGNet and PPNet. On PathNet, MTGCN ranked second, HGDC third and the SVM fourth. DriverJinn ranked 4th of 9 methods by AUPRC on GGNet, 5th on PPNet and 7th on PathNet. It outperformed GAT on every network and GCN clearly only on GGNet. On GGNet and PPNet it was comparable to EMOGI, ChebNet and MTGCN, with paired fold differences within the fold-to-fold SD. On PathNet it ranked below every method except GCN and GAT, 0.056 behind MTGCN. DriverJinn's best configuration overall, PathNet with priority elimination at ρ = 0.2 (AUPRC 0.804 as average precision), would also rank below SCIS-CDG, MTGCN, HGDC and the SVM on PathNet. On these splits, therefore, DriverJinn does not improve on existing methods in predictive accuracy.

**Table 2. Comparison with published methods on HGDC's repeat-0 test folds.** Values are mean ± SD over five folds; AUPRC is trapezoidal. Methods are sorted by AUPRC within each network, and the best value per network is shown in bold. The last column gives the number of test folds (out of 5) in which DriverJinn's AUPRC exceeded that method's.

| Network | Method | AUROC | AUPRC | P@50 | DriverJinn wins |
|---------|--------|-------|-------|------|-----------------|
| GGNet | SCIS-CDG | **0.851 ± 0.017** | **0.807 ± 0.025** | **0.912 ± 0.046** | 0 |
| GGNet | HGDC | 0.827 ± 0.021 | 0.778 ± 0.023 | 0.892 ± 0.052 | 0 |
| GGNet | SVM | 0.841 ± 0.022 | 0.777 ± 0.042 | 0.880 ± 0.042 | 1 |
| GGNet | *DriverJinn* | 0.813 ± 0.020 | 0.750 ± 0.017 | 0.864 ± 0.043 | — |
| GGNet | MTGCN | 0.818 ± 0.028 | 0.749 ± 0.047 | 0.824 ± 0.085 | 2 |
| GGNet | ChebNet | 0.788 ± 0.025 | 0.734 ± 0.033 | 0.852 ± 0.063 | 3 |
| GGNet | EMOGI | 0.787 ± 0.018 | 0.730 ± 0.027 | 0.836 ± 0.057 | 4 |
| GGNet | GCN | 0.619 ± 0.031 | 0.510 ± 0.033 | 0.596 ± 0.070 | 5 |
| GGNet | GAT | 0.588 ± 0.031 | 0.467 ± 0.033 | 0.480 ± 0.032 | 5 |
| PathNet | SCIS-CDG | **0.870 ± 0.018** | **0.863 ± 0.014** | **0.932 ± 0.018** | 0 |
| PathNet | MTGCN | 0.850 ± 0.023 | 0.836 ± 0.018 | 0.912 ± 0.011 | 1 |
| PathNet | HGDC | 0.840 ± 0.025 | 0.828 ± 0.030 | 0.900 ± 0.037 | 1 |
| PathNet | SVM | 0.843 ± 0.019 | 0.822 ± 0.018 | 0.892 ± 0.018 | 1 |
| PathNet | EMOGI | 0.828 ± 0.022 | 0.814 ± 0.017 | 0.884 ± 0.026 | 1 |
| PathNet | ChebNet | 0.825 ± 0.011 | 0.812 ± 0.009 | 0.884 ± 0.036 | 1 |
| PathNet | *DriverJinn* | 0.822 ± 0.018 | 0.780 ± 0.038 | 0.840 ± 0.060 | — |
| PathNet | GCN | 0.801 ± 0.045 | 0.773 ± 0.051 | 0.860 ± 0.035 | 3 |
| PathNet | GAT | 0.788 ± 0.015 | 0.745 ± 0.020 | 0.816 ± 0.030 | 4 |
| PPNet | SCIS-CDG | **0.861 ± 0.016** | **0.833 ± 0.022** | **0.948 ± 0.023** | 0 |
| PPNet | HGDC | 0.836 ± 0.014 | 0.794 ± 0.014 | 0.900 ± 0.024 | 1 |
| PPNet | SVM | 0.839 ± 0.014 | 0.786 ± 0.033 | 0.896 ± 0.017 | 1 |
| PPNet | EMOGI | 0.826 ± 0.010 | 0.762 ± 0.033 | 0.836 ± 0.078 | 2 |
| PPNet | *DriverJinn* | 0.828 ± 0.031 | 0.760 ± 0.048 | 0.836 ± 0.065 | — |
| PPNet | ChebNet | 0.826 ± 0.020 | 0.760 ± 0.023 | 0.848 ± 0.039 | 3 |
| PPNet | MTGCN | 0.821 ± 0.015 | 0.738 ± 0.029 | 0.800 ± 0.051 | 3 |
| PPNet | GCN | 0.803 ± 0.019 | 0.733 ± 0.018 | 0.832 ± 0.030 | 3 |
| PPNet | GAT | 0.769 ± 0.049 | 0.677 ± 0.070 | 0.776 ± 0.103 | 5 |

## 3.3 The choice of network matters more than the augmentation setting

Network choice was the largest source of variation in performance. Averaged over the six augmentation settings, test AUPRC was 0.791 on PathNet, 0.766 on PPNet and 0.747 on GGNet (Fig 2a).

By contrast, the elimination strategy and ratio had only small effects. Within a network, AUPRC varied by 0.016 (PPNet) to 0.025 (PathNet) across the six settings, which is comparable to the fold-to-fold SD of individual configurations (0.017–0.055). On GGNet, five of the six settings fell within 0.004 of one another, and only coarsening at ρ = 0.1 was noticeably lower. On PathNet, random elimination had a 0.012–0.022 lower mean AUPRC than priority and coarsening at both ratios. Paired fold-level tests on the five shared HGDC splits found no detectable effect of strategy or ratio: within each network, a Friedman test across the six settings was non-significant (AUPRC p = 0.64, 0.26 and 0.96 for GGNet, PPNet and PathNet), and the lower PathNet mean for random elimination was not consistent across folds (random lower in 2–3 of 5 folds per comparison; paired t-test p ≥ 0.28). With five folds, a two-sided Wilcoxon signed-rank test cannot reach p < 0.0625, so these tests can only detect large, fold-consistent differences.

The gene rankings themselves were also robust to the augmentation setting. On GGNet, the Jaccard overlap of adjusted consensus candidates (§3.7) between pairs of augmentation settings ranged from 0.55 to 0.85 (Fig 2b).

![Fig 2](Downstream/plots/publication/Fig3_robustness.png)

**Fig 2. Robustness across augmentation settings and folds.** (a) Test AUPRC (mean ± SD over five folds) for each augmentation setting on each network. (b) Jaccard overlap of adjusted consensus candidates between pairs of augmentation settings on GGNet. (c) Within-fold rank of canonical drivers in the full 11,183-gene GGNet ranking (reference configuration), on a log colour scale. The outlined cell in each row marks the fold in which that gene was a held-out test gene. Side bar, CGC v103 status (orange, Tier 1; yellow, Tier 2; grey, not in CGC).

These comparisons address how the augmentation is configured, not whether it helps. To measure what each component contributes, we retrained the reference augmentation setting (random elimination, ρ = 0.2) on all three networks with one component changed at a time, using the same hyperparameters and splits (Supplementary Table S1). The variants were: no contrastive loss, so that training uses the ranking loss alone and the Schur views are never used; no curvature features, which removes the 15 curvature descriptors from the input; and each of the four alternative attention modes in place of the default hybrid mode (Methods S4.1). We compared each variant with the full model fold by fold (paired t-test, five folds).

No change had a consistent effect across the three networks. Removing contrastive augmentation lowered AUPRC on PathNet (−0.022, P = 0.05) and GGNet (−0.011, P = 0.02) but not on PPNet (+0.002), and on PathNet it also lowered NDCG@50 by 0.053 (P = 0.04). Removing the curvature features changed AUPRC by at most 0.009 on any network. No alternative attention mode was significantly worse than the hybrid mode. The gated mode was slightly lower on GGNet and PPNet (−0.011 and −0.006, P ≥ 0.46), and the other three modes matched or exceeded hybrid on every network. Standard attention is the only mode that splits the edges by curvature: its curvature-specific pathways run on the edges at or above, and at or below, the median curvature (Methods S4.4), and curvature does not enter its attention scores. It matched or exceeded the hybrid mode on every network (ΔAUPRC +0.004 to +0.023). None of these differences survives correction for the 72 comparisons made, and all are smaller than the fold-to-fold SD of the configurations in Table 1 (0.017–0.055). The full model was also trained in a separate batch from the variants, so part of each difference is run-to-run variation. Within the precision of five-fold cross-validation, neither the curvature features nor curvature in the attention scores is needed for predictive accuracy, and the contrastive augmentation contributes at most a small, network-dependent gain.

## 3.4 Recovery of known drivers

DriverJinn places known drivers at the top of held-out rankings (Fig 3). In the reference configuration, Precision@10 was 0.96, a 2.5-fold enrichment over random; Precision@50 was 0.86 (2.2-fold) and Precision@200 was 0.59 (1.5-fold) (Fig 3a). Screening the top 10% of each test ranking recovered 23% of that fold's drivers (Fig 3b).

To assess how labelled genes rank when they are not seen during training, we computed each gene's out-of-fold percentile, defined as its percentile position in the fold in which it was held out. This score clearly separated COSMIC Cancer Gene Census (CGC) v103 genes from other labelled genes. The median out-of-fold percentile was 0.77 for CGC Tier 1 genes (n = 484) and 0.37 for non-CGC labelled genes (n = 1,223), most of which are HGDC non-drivers (one-sided Mann–Whitney U test, P = 3.5 × 10⁻⁹¹). CGC Tier 2 genes (n = 102) were also ranked above non-CGC genes (P = 7.2 × 10⁻²¹) (Fig 3c).

![Fig 3](Downstream/plots/publication/Fig2_ranking.png)

**Fig 3. Recovery of known drivers in held-out test folds (reference configuration).** (a) Precision@K against K (log scale): mean over folds with ±1 SD band. Labels give the enrichment over random at K = 10, 50 and 200; dashed line, random ranking. (b) Fraction of each fold's drivers recovered when screening the top x% of the test ranking; dashed line, random ranking. (c) Out-of-fold percentile of labelled genes by CGC v103 tier. P values, one-sided Mann–Whitney U test against non-CGC genes.

The top of the ranking was stable across folds. ATM, EP300, ARID1A, CREBBP, KMT2C and KMT2D ranked within the top 10 of the full 11,183-gene ranking in most folds, including the fold in which each was a held-out test gene (Fig 2c). The same canonical drivers led the rankings on every network: ATM, KMT2C, CREBBP, KMT2D, KDM6A, EP300 and SMARCA4 had mean ranks between 2.7 and 23 across GGNet, PathNet and PPNet.

## 3.5 Pathway attention does not explain the predictions

DriverJinn combines six message-passing pathways using per-gene attention weights. The pathways are named by edge set (positively curved, negatively curved or all edges) and hop distance (1-hop or 2-hop). In the hybrid attention mode used for every main result, however, the edges are not split by curvature. All three edge-set pathways propagate over the full network, and curvature enters only through the attention scores inside each pathway (Methods S4.4). At each hop distance the three pathways therefore have the same architecture and the same input, and they differ only in their random initialisation. Their names do not describe the edges they use, so we do not read their weights as reliance on positively or negatively curved interactions.

We recomputed the pathway weights for every gene from all 90 trained models (18 configurations × 5 folds). In every fold, the recomputed driver scores matched the reported ones (Spearman r_s ≥ 0.99999), so the weights belong to the models evaluated above. We extracted the same weights from the replication run (§3.1).

The weights were close to uniform. On average, 1-hop pathways received more weight than 2-hop pathways: 0.18–0.21 against 0.13–0.15 per pathway, where uniform weighting gives 1/6 ≈ 0.167. Individual genes departed little from this average. Across genes, the SD of each pathway's weight was 0.02–0.04, and the median gene's weights had a normalised entropy of 0.99, where 1 means perfectly uniform (Fig 4a).

Held-out drivers and non-drivers differed only slightly, and not reproducibly. In the main run, drivers drew about 0.005 more weight than non-drivers from the group of pathways named "positively curved", on a group share of about 0.33 (significant in 17 of 18 configurations; two-sided Mann–Whitney U test, P < 0.05). In the replication run the direction of this difference reversed on GGNet and PathNet (5 of 6 and 4 of 6 configurations) and held only on PPNet. This is what would be expected of pathway groups that are interchangeable up to initialisation. The only pattern seen in both runs was at the hop level, on PathNet, where drivers drew more weight from 2-hop than from 1-hop pathways. This was consistent in the replication run (6 of 6 configurations) but only partial in the main run (Fig 4b). The weights also tracked the model's own output: the weight on one pathway group correlated with the driver score (median r_s over folds 0.30–0.58), so any driver–non-driver difference partly restates the score rather than explaining it.

Attention profiles of individual genes were also unstable. Gene-level correlations of a pathway group's weight between folds of the same configuration ranged from r_s = 0.16 to 0.66 and were lowest on GGNet. After averaging over folds, agreement between configurations rose to r_s = 0.54 on GGNet, 0.82 on PPNet and 0.80 on PathNet (Fig 4c).

To test whether the weights reflect what the model relies on, we removed each of the six pathways from the aggregator in turn, as well as each group of three pathways sharing an edge-set name, and re-scored every gene with all 90 models. No pathway was needed for accuracy: removing any one pathway or group changed mean test AUROC by at most 0.008 (worst single fold −0.036). The weights were also a poor guide to reliance. Within a gene, the ranking of the six pathways by weight did not match their ranking by the score change on removal on PPNet and PathNet (mean r_s −0.08 and −0.03), and matched only weakly on GGNet (0.33). Removing a gene's highest-weighted pathway changed its score more than removing its lowest-weighted one in 72% of genes on GGNet, but in only about half on PPNet and PathNet, no better than chance (Fig 4d). Pathway attention is therefore not a faithful explanation of DriverJinn's predictions, and we do not use it to explain individual genes. Section 3.10 instead tests an explanation directly against the model's output.

`[TBD-FIG: Fig 4. Pathway attention. Suggested panels: (a) distribution of per-gene pathway weights (dashed line, uniform = 1/6); (b) driver − non-driver difference in weight per pathway group and per hop distance, main vs replication run; (c) fold-to-fold and configuration-to-configuration stability of per-gene weights; (d) score change on removing each gene's highest- vs lowest-weighted pathway. Sources: Downstream/pathway_attention_analysis_1016/ and _1113/ (attn_analysis.py), Downstream/pathway_masking_1016/ (mask_analysis.py). This figure could move to the Supplement; that would renumber Figs 5–8.]`

## 3.6 Raw rankings are biased toward network hubs and long genes

Two systematic biases were evident in the raw rankings. The first was a bias toward highly connected genes. The out-of-fold percentile of labelled genes increased with network degree (Spearman r_s = 0.32 on GGNet; Fig 5a), and discrimination was weakest among poorly connected genes: test AUROC computed within the lowest-degree quintile (degree 1–17) was about 0.73, compared with 0.76–0.83 in the other quintiles (Fig 5b). Among unlabelled genes, the ubiquitin hubs UBC, UBB and RPS27A were among the highest ranked on GGNet.

The second was a bias toward long genes. Across configurations, 41–73% of raw consensus candidates fell in the longest decile of coding sequence (CDS) length, where 10% would be expected by chance, and their median CDS length was 2.8–7.9 kb (Fig 5c). These candidates included TTN, OBSCN, SYNE1, DST, MACF1 and RYR2. Long genes accumulate passenger mutations in proportion to their length and are a well-known source of false positives in driver prediction.

To correct for both biases, we ranked each unlabelled gene only against unlabelled genes of similar CDS length and network degree, and we removed FLAGS genes, which are frequently mutated by chance [67] (Methods §2.7). After adjustment, no more than 0–4 consensus candidates per configuration (at most 5.2%) fell in the longest length decile, and their median CDS length dropped to 1.1–1.5 kb (Fig 5c). The adjustment changed the candidate lists substantially: only 16–38 genes per configuration were shared between the raw and adjusted lists. All candidate analyses below use the adjusted lists unless stated otherwise.

![Fig 5](Downstream/plots/publication/Fig4_bias.png)

**Fig 5. Bias toward network hubs and long genes, and its correction.** (a) Out-of-fold percentile of labelled genes against GGNet degree (hexagonal bins, coloured by gene count; orange, binned median). (b) Test AUROC within degree quintiles of drivers (number of drivers per quintile in parentheses), mean ± SD over folds. Dashed line, overall test AUROC; dotted line, random ranking. (c) Percentage of consensus candidates in the longest CDS-length decile, per configuration, before and after length/degree adjustment. Dashed line, 10% expected by chance. (d) Odds ratio for enrichment of CGC v103 genes among consensus candidates, per configuration, for raw (grey) and adjusted (coloured) rankings. Open symbols, P ≥ 0.05 (one-sided Fisher's exact test).

## 3.7 Consensus candidates are enriched for unlabelled cancer genes

A small number of CGC v103 genes are not labelled in HGDC, so DriverJinn never sees them as positives during training. These genes provide an external check on how the model ranks unlabelled genes. We defined a consensus candidate as an unlabelled gene that ranked among the top 100 unlabelled genes in at least three of the five folds.

In 15 of the 18 configurations, adjusted consensus candidates (51–84 genes per configuration) were enriched for unlabelled CGC genes relative to all other unlabelled genes (one-sided Fisher's exact test, P < 0.05; odds ratio 5.5–9.6; Fig 5d). The three exceptions were GGNet coarsening at ρ = 0.1 (P = 0.10), PPNet random at ρ = 0.1 (P = 0.07) and PPNet random at ρ = 0.2 (P = 0.35). The absolute numbers are small, with 1–4 CGC genes per configuration, because HGDC already labels most CGC genes. The recovered CGC genes include ITGB1, CBFB, CTNNA1 and POLR2A.

Length and degree adjustment lowered the odds ratios but made the enrichment more consistent across networks. With the raw lists, odds ratios were 6.4–16.9 and enrichment was significant in all 12 GGNet and PathNet configurations, but in none of the six PPNet configurations. After adjustment, four of the six PPNet configurations were significant (Fig 5d). This pattern suggests that part of the raw enrichment on GGNet and PathNet came from long, highly connected CGC genes, and that the same bias masked the signal on PPNet.

No COSMIC hallmark of cancer was enriched among consensus candidates (smallest unadjusted P = 0.30). This test has limited power, because hallmarks are annotated only for CGC genes and HGDC already labels about 94% of them.

## 3.8 Robust candidates and the pathways they share

Candidate lists depended strongly on the network. Among adjusted consensus candidates under random elimination at ρ = 0.2, 72 were found only on GGNet, 49 only on PPNet and 37 only on PathNet, and just 2 were found on all three networks (Fig 6a). Because the three networks are built from different types of evidence, we treated recurrence across configurations, and especially across networks, as the main indicator of a robust prediction. We therefore ranked candidates by the number of the 18 configurations in which they were recovered.

Twenty-four unlabelled genes were adjusted consensus candidates in at least 8 of the 18 configurations (Fig 6b; Table 3). The most robust were EPHA2 (18 of 18), ITGB1 (17; a CGC Tier 2 gene not labelled by HGDC), HDAC1 (17), ITGB3 (13) and HDAC2 (13). Adjustment generally strengthened these genes: 21 of the 24 were recovered in more configurations after adjustment than before. Four of them, SH3GL2, CRKL, MNAT1 and RFC2, were not consensus candidates in any raw configuration, because longer or more highly connected genes had pushed them down the raw rankings.

Based on UniProt functional annotation, the 24 genes fall into five groups: integrin adhesion (ITGB1, ITGB3, ITGA2B, FLRT2); receptor tyrosine kinase (RTK) signalling (EPHA2, SH3GL2, SHC1, CRKL, BTC, FYN); chromatin regulation and transcription factors (HDAC1, HDAC2, CBFB, BRD2, PRMT6, MEIS1); RNA polymerase II and its associated kinase (POLR2K, POLR2C, POLR2G, MNAT1); and cell cycle and survival (CDKN2B, PPP1R13L, RFC2, BNIP3L). On GGNet, the robust candidates are connected to one another and to a shared set of CGC Tier 1 neighbours, including HSP90AB1, PBX1, HMGA1, ZFHX3, NSD2 and LRP1B (Fig 6c).

These groups differed in which networks recovered them. The four RNA polymerase II genes were consensus candidates in all six GGNet configurations but rarely on PPNet. Conversely, CBFB, BRD2, PRMT6, MEIS1, CDKN2B and PPP1R13L were recovered on PathNet and PPNet but never on GGNet. Only EPHA2, ITGB1 and HDAC1 were recovered in at least five of the six configurations on every network.

Robust candidates were only partly reproducible between independently trained runs. In the replication run (§3.1), adjusted consensus candidates were again enriched for unlabelled CGC genes, in 14 of 18 configurations, and 24 genes again met the 8-of-18 criterion. However, only 13 of these were shared with Table 3: EPHA2, ITGB1, ITGB3, ITGA2B, HDAC1, HDAC2, CBFB, MEIS1, CDKN2B, PPP1R13L, POLR2C, RFC2 and SHC1 (Table 3, last column). ITGB1 and HDAC1 remained among the most robust genes, each a consensus candidate in at least 15 configurations, whereas EPHA2 fell from 18 to 9 configurations. Candidate lists from a single training run are therefore partly stochastic, even when their aggregate CGC enrichment is stable. We regard the 13 genes recovered in both runs as the most reliable predictions.

**Table 3. Robust candidates: unlabelled genes that are adjusted consensus candidates in at least 8 of 18 configurations.** Network columns give the number of configurations (out of 6 per network) in which the gene is a consensus candidate. "Raw" gives the total across all 18 configurations for the unadjusted ranking. "Replicated" marks genes that also met the 8-of-18 criterion in the independently trained replication run. FLRT2 is not present in PathNet.

| Gene | Group | GGNet | PathNet | PPNet | Total | Raw | CGC | Replicated |
|------|-------|-------|---------|-------|-------|-----|-----|------------|
| EPHA2 | RTK signalling | 6 | 6 | 6 | 18 | 13 | — | ✓ |
| ITGB1 | Integrin adhesion | 6 | 6 | 5 | 17 | 15 | Tier 2 | ✓ |
| HDAC1 | Chromatin & TFs | 6 | 5 | 6 | 17 | 12 | — | ✓ |
| ITGB3 | Integrin adhesion | 2 | 5 | 6 | 13 | 12 | — | ✓ |
| HDAC2 | Chromatin & TFs | 6 | 6 | 1 | 13 | 8 | — | ✓ |
| SH3GL2 | RTK signalling | 6 | 1 | 5 | 12 | 0 | — | — |
| CBFB | Chromatin & TFs | 0 | 6 | 6 | 12 | 6 | Tier 1 | ✓ |
| POLR2K | RNA Pol II | 6 | 3 | 3 | 12 | 4 | — | — |
| CDKN2B | Cell cycle/survival | 0 | 6 | 6 | 12 | 2 | — | ✓ |
| BRD2 | Chromatin & TFs | 0 | 5 | 6 | 11 | 11 | — | — |
| PRMT6 | Chromatin & TFs | 0 | 5 | 6 | 11 | 4 | — | — |
| MEIS1 | Chromatin & TFs | 0 | 5 | 6 | 11 | 11 | — | ✓ |
| PPP1R13L | Cell cycle/survival | 0 | 5 | 6 | 11 | 12 | — | ✓ |
| SHC1 | RTK signalling | 1 | 3 | 6 | 10 | 3 | — | ✓ |
| CRKL | RTK signalling | 0 | 4 | 6 | 10 | 0 | — | — |
| BTC | RTK signalling | 0 | 6 | 4 | 10 | 2 | — | — |
| POLR2C | RNA Pol II | 6 | 4 | 0 | 10 | 6 | — | ✓ |
| ITGA2B | Integrin adhesion | 5 | 1 | 3 | 9 | 5 | — | ✓ |
| FYN | RTK signalling | 6 | 1 | 2 | 9 | 3 | — | — |
| FLRT2 | Integrin adhesion | 4 | — | 4 | 8 | 5 | — | — |
| POLR2G | RNA Pol II | 6 | 2 | 0 | 8 | 6 | — | — |
| MNAT1 | RNA Pol II | 6 | 0 | 2 | 8 | 0 | — | — |
| RFC2 | Cell cycle/survival | 6 | 2 | 0 | 8 | 0 | — | ✓ |
| BNIP3L | Cell cycle/survival | 0 | 6 | 2 | 8 | 2 | — | — |

To examine a broader set of predictions, we took the 190 non-CGC genes that were adjusted consensus candidates in at least three configurations and tested them for KEGG pathway enrichment against all unlabelled genes (one-sided Fisher's exact test with Benjamini–Hochberg correction; Fig 6d). These genes were enriched for cancer and growth-signalling pathways, including Pathways in cancer (28 genes, 4.4-fold, FDR = 1.2 × 10⁻⁸), Rap1 signalling (17 genes, 6.2-fold, FDR = 2.4 × 10⁻⁷), Ras signalling (15 genes, 5.1-fold), MAPK signalling (17 genes, 4.2-fold), Cell cycle (11 genes, 7.0-fold) and Melanoma (7 genes, 12.3-fold). They were also enriched for RNA polymerase (6 genes, 13.8-fold) and Basal transcription factors (7 genes, 10.6-fold), reflecting the RNA polymerase II group recovered on GGNet.

![Fig 6](Downstream/plots/publication/Fig5_candidates.png)

`[Figure file pending: Fig 6a is panel c of Fig3_robustness.png and must be moved into this figure in publication_figures.qmd; the current Fig5_candidates.png panels a–c become b–d.]`

**Fig 6. Robust candidates and the pathways they share.** (a) Adjusted consensus candidates under random elimination at ρ = 0.2, grouped by the combination of networks on which they were recovered. (b) The 24 unlabelled genes that were adjusted consensus candidates in at least 8 of 18 configurations. Heatmap, number of configurations per network (out of 6); bars, total across all 18; diamonds, total under the raw ranking. Asterisk, CGC gene not labelled by HGDC; side bar, functional group. (c) GGNet subnetwork of the robust candidates (circles, coloured by functional group) and their CGC Tier 1 neighbours (orange squares). Dark edges join two robust candidates. (d) KEGG pathways enriched among the 190 non-CGC genes that were adjusted consensus candidates in at least 3 configurations (one-sided Fisher's exact test, Benjamini–Hochberg FDR < 0.05). Point size, number of genes; colour, −log₁₀ FDR; dashed line, no enrichment.

## 3.9 DriverJinn's distinctive candidates are neighbours of known drivers

To ask what the network model contributes beyond its input features, we ran two simpler rankers through the same bias-adjusted consensus procedure (§3.6–3.7). The first was the SVM from Table 2, which sees only the 58 input features and not the network. The second was personalised PageRank seeded from each fold's training drivers (restart probability 0.15), which sees only the network and not the features. We compared each ranker's consensus candidates with DriverJinn's network-level candidates, defined as genes that were adjusted consensus candidates in at least 3 of the 6 configurations on a network (Table 4).

The SVM nominated largely different genes. Its candidates overlapped DriverJinn's with a Jaccard index of only 0.03–0.18 per network. For comparison, DriverJinn's candidate lists from different augmentation settings on the same network overlapped with a median Jaccard index of 0.48–0.68. The SVM recovered only 8 of the 24 robust candidates in Table 3, and it missed EPHA2, ITGB1 and HDAC1 on every network. Its candidates were nevertheless at least as enriched for unlabelled CGC genes as DriverJinn's on two networks: the odds ratio was 12.4 on GGNet and 15.3 on PPNet (both P < 0.001), against a median of 5.6 and 6.3 for DriverJinn. On PathNet, the SVM's enrichment was not significant (odds ratio 2.9, P = 0.16), whereas DriverJinn's was significant in all six configurations (median odds ratio 7.4). Using the network therefore changes which genes are nominated, but on this external check it does not consistently nominate better ones.

The genes that only DriverJinn nominated were strongly concentrated next to known drivers (Table 4). For each candidate, we computed the fraction of its network neighbours that are labelled drivers and compared it with the mean for unlabelled genes in the same degree decile. Candidates found only by DriverJinn had 2.1 (GGNet), 2.8 (PathNet) and 4.2 (PPNet) times the expected fraction of driver neighbours. Candidates found only by the SVM had 0.95, 1.2 and 1.5 times the expected fraction. On PathNet and PPNet, 96% and 99% of DriverJinn-only candidates were adjacent to at least one labelled driver, compared with 70% and 71% of SVM-only candidates (Mann–Whitney U test on the driver-neighbour fraction, P = 9 × 10⁻⁸ and 7 × 10⁻¹⁶). On GGNet the difference was in the same direction but not significant (P = 0.15).

Network propagation alone did not reproduce DriverJinn's candidates. Personalised PageRank ranked held-out drivers reasonably well on PathNet and PPNet (test AUROC 0.79 and 0.77) but poorly on GGNet (0.65). Its candidates overlapped DriverJinn's with a Jaccard index of at most 0.02, and they included at most 4 of the genes that only DriverJinn nominated on each network. Ranking genes simply by the fraction of their neighbours that are training drivers did no better: Jaccard index at most 0.08, recovering at most 10 such genes per network. DriverJinn's distinctive candidates therefore combine driver-like input features with proximity to known drivers, and neither the feature-only nor the network-only ranker finds them alone. This is the clearest account we have of what the network model adds, and it is a form of guilt by association rather than a signal specific to edge curvature.

**Table 4. Candidates from DriverJinn, a feature-only ranker and a network-only ranker.** All rankers were passed through the same length/degree adjustment, FLAGS filter and consensus rule (top 100 unlabelled genes in ≥ 3 of 5 folds). For DriverJinn, test AUROC is for the reference configuration (Table 2), and the candidate count and CGC odds ratio are medians over the six configurations on each network. Overlap is the Jaccard index with DriverJinn's network-level candidates (consensus in ≥ 3 of 6 configurations). Driver-neighbour ratio is the mean fraction of a gene's neighbours that are labelled drivers, relative to unlabelled genes of the same degree decile. It is given for candidates found only by DriverJinn and only by the SVM.

| Network | Ranker | Input | Test AUROC | Candidates | Unlabelled CGC: n (OR) | Overlap with DriverJinn | Driver-neighbour ratio |
|---------|--------|-------|-----------|------------|------------------------|-------------------------|------------------------|
| GGNet | DriverJinn | features + network | 0.813 | 81 | median OR 5.6 | — | 2.06 (DriverJinn only) |
| GGNet | SVM | features | 0.841 | 82 | 6 (12.4) | 0.18 | 0.95 (SVM only) |
| GGNet | PageRank | network | 0.650 | 100 | 0 (—) | 0.00 | — |
| PathNet | DriverJinn | features + network | 0.822 | 62 | median OR 7.4 | — | 2.76 (DriverJinn only) |
| PathNet | SVM | features | 0.843 | 86 | 2 (2.9) | 0.04 | 1.23 (SVM only) |
| PathNet | PageRank | network | 0.794 | 98 | 3 (3.9) | 0.01 | — |
| PPNet | DriverJinn | features + network | 0.828 | 72 | median OR 6.3 | — | 4.21 (DriverJinn only) |
| PPNet | SVM | features | 0.839 | 82 | 7 (15.3) | 0.03 | 1.52 (SVM only) |
| PPNet | PageRank | network | 0.765 | 100 | 2 (3.1) | 0.02 | — |

## 3.10 Each candidate is explained by the known drivers near it

Section 3.9 showed that DriverJinn's distinctive candidates sit next to known drivers, but only as a correlation. Here we tested this directly on the trained model. For each of the 24 robust candidates (Table 3), we removed its edges to labelled drivers and re-scored every gene with the trained model. Edges were removed in both directions, and two-hop propagation was rebuilt from the remaining edges, so a removed edge disappeared from every pathway. The curvature of the remaining edges was not recomputed. Labels never enter the forward pass, so a driver can raise a candidate's score only through its input features. Unlike attention (§3.5), this explanation is checked against the model's own output. Each candidate was analysed only on the networks on which it was a consensus candidate in at least one configuration (Table 3). Two such pairs could not be tested because the gene has no labelled-driver neighbour on that network: ITGB3 on GGNet (2 configurations) and MEIS1 on PathNet (5 configurations). Their recovery on those networks cannot rest on adjacent drivers. This left 14 genes on GGNet, 21 on PathNet and 21 on PPNet, giving 1,680 cases over 6 configurations × 5 folds. As in §3.9, "labelled driver" includes the drivers held out in that fold.

### 3.10.1 Removing driver edges lowers candidates far more than removing matched non-driver edges

Removing a candidate's edges to labelled drivers moved it down the ranking in 95% of cases, by a median of 97 ranks (Fig 7a). These edges made up a median of 23% of the candidate's edges (13% on GGNet, 30% on PathNet and 26% on PPNet). As a control, we removed the same number of edges to randomly chosen non-driver neighbours, with five draws per case. The controls moved candidates slightly up (median −15 ranks), so if anything, a candidate's non-driver neighbours lowered its score. The driver cut moved the candidate further down than all five controls in 90% of cases (two-sided Wilcoxon signed-rank test against the control median, P = 4 × 10⁻²³³). The effect was largest on PPNet (median +172 ranks vs −32 for the controls; the driver cut exceeded all controls in 92% of cases), followed by PathNet (+114 vs −16; 84%) and GGNet (+32 vs −4; 96%). BRD2's only neighbour on PathNet is KRAS, so no matched control could be built for it (30 cases).

Three candidate–network pairs did not follow this pattern. On PathNet, removing ITGB1's driver edges barely moved it (median +1 rank, exceeding all controls in 27% of cases), and PPP1R13L moved up (−7.5 vs +5 for the controls). On PPNet, CDKN2B also moved up (−29.5 vs +36.5). On GGNet, ITGB1 and HDAC1 moved by a median of only 3 ranks, although this still exceeded all controls in 93% and 83% of cases. These two genes are hubs on GGNet (461 and 219 neighbours), and drivers make up only 12% and 11% of their neighbours.

**Fig 7. Each robust candidate's score rests on its known-driver neighbours.** (a) Rank change of each robust candidate when all its edges to labelled drivers are removed (filled, coloured by network), or when the same number of edges to random non-driver neighbours are removed (open; median of 5 controls). Positive values move the candidate down. Medians over 6 configurations × 5 folds; symmetric-log axis; rows grouped by functional group as in Fig 6b. Only networks on which the gene is a robust candidate are shown. (b) Share of the candidate's total score drop attributable to each driver when driver edges are removed one at a time (random elimination, ρ = 0.2; mean over 5 folds; the largest value over the networks on which the gene is a candidate). Columns are the drivers that are the top supporter of at least one candidate on some network. (c) Case studies on PPNet: rank change after removing each of the top 5 supporting driver edges (mean ± SD over 5 folds). (d) Replication: per-candidate effect (driver cut minus control median) in the main run against an independently trained replication run.

![Fig 7](Downstream/plots/publication/Fig7_neighbours.png)

### 3.10.2 Each candidate rests on a few recurrent drivers

For random elimination at ρ = 0.2, we also removed one driver edge at a time and measured the drop in the candidate's score. Each driver's support is its share of the summed drop over all of the candidate's driver edges (Table 5; Fig 7b). Candidates had a median of 13 (PathNet), 17 (GGNet) and 29 (PPNet) driver neighbours, but their support was concentrated. The top driver accounted for a median of 27% (GGNet), 33% (PathNet) and 38% (PPNet) of the drop, and 4–6 drivers accounted for 80% of it. The explanations were stable across folds: in 86% of candidate–network pairs, the top driver was among the three largest contributors in all five folds.

Candidates in the same functional group relied on the same drivers (Fig 7b). On PathNet and PPNet, the RNA Pol II subunits POLR2C, POLR2G and POLR2K, together with PRMT6, MEIS1 and CBFB, drew most of their support from the histone methyltransferases KMT2D and KMT2C. Integrin and RTK-signalling candidates (ITGB1, ITGB3, ITGA2B, EPHA2, CRKL, BTC, FYN and SHC1) drew theirs mainly from PIK3CA, followed by KRAS or PTEN. PPP1R13L, BNIP3L and RFC2 rested on TP53. Several candidates rested mainly on a single driver: PPP1R13L on TP53 (83% of the drop on PPNet, with TP63 accounting for the rest), BNIP3L on TP53 (77% on PPNet and 74% on PathNet), CDKN2B on CDKN2A (60% on PPNet) and ITGA2B on FAT1 (87% on GGNet). FLRT2 on PPNet and BRD2 on PathNet each have a single driver neighbour (FGF2 and KRAS, respectively).

The effects of single edges were not additive. On PPNet, removing CDKN2B's edge to CDKN2A alone moved CDKN2B down by a mean of 112 ranks, yet removing all 13 of its driver edges moved it up by a median of 30 ranks. Leave-one-out shares therefore measure each driver's marginal contribution with all other edges in place. They are not a decomposition of the total effect in §3.10.1.

**Table 5. The drivers each robust candidate depends on.** The two drivers with the largest share of the candidate's score drop under leave-one-out removal (random elimination, ρ = 0.2, main run; mean share over 5 folds). —, not a candidate on that network, or no labelled-driver neighbour (ITGB3 on GGNet, MEIS1 on PathNet). †, fewer than 2 of the top 3 drivers are shared with the replication run. Full table, including the top 3 drivers and their fold recurrence: `Downstream/plots/publication/tables/neighbour_support.csv`.

| Gene | Group | GGNet | PathNet | PPNet |
|---|---|---|---|---|
| *ITGB1* | Integrin adhesion | KMT2D (0.16), PTEN (0.08)† | PIK3CA (0.19), PTEN (0.13) | PIK3CA (0.34), PTEN (0.12) |
| *ITGB3* | Integrin adhesion | — | KRAS (0.17), PIK3CA (0.13) | PIK3CA (0.27), KRAS (0.12) |
| *ITGA2B* | Integrin adhesion | FAT1 (0.87), AFF1 (0.13) | PIK3CA (0.34), PIK3R1 (0.21) | PIK3CA (0.26), KMT2D (0.15) |
| *FLRT2* | Integrin adhesion | ITGAV (0.26), ASXL2 (0.15) | — | FGF2 (1.00) |
| *EPHA2* | RTK signalling | JAK1 (0.25), MTOR (0.17) | CTNNB1 (0.30), FGF2 (0.18) | PIK3CA (0.47), PIK3R1 (0.15) |
| *SH3GL2* | RTK signalling | KMT2C (0.41), LRP1B (0.28) | MET (0.30), EGF (0.28) | MET (0.21), NTRK1 (0.13) |
| *SHC1* | RTK signalling | KMT2D (0.19), MUC16 (0.17) | PIK3CA (0.10), PTEN (0.07) | PIK3CA (0.16), PTEN (0.07)† |
| *CRKL* | RTK signalling | — | PIK3CA (0.25), KRAS (0.19) | PIK3CA (0.41), BRAF (0.17) |
| *BTC* | RTK signalling | — | KRAS (0.39), ERBB4 (0.24) | PIK3CA (0.50), KRAS (0.15) |
| *FYN* | RTK signalling | ERBB4 (0.18), NCOR2 (0.12) | PIK3CA (0.15), CTNNB1 (0.10) | PIK3CA (0.16), KRAS (0.07) |
| *HDAC1* | Chromatin & TFs | ERBB4 (0.23), FGF2 (0.11)† | KMT2D (0.21), KMT2C (0.19) | TP53 (0.13), KMT2D (0.09) |
| *HDAC2* | Chromatin & TFs | SMARCA4 (0.13), ARID1B (0.08)† | SMARCA4 (0.24), TP53 (0.19) | TP53 (0.26), EP300 (0.07) |
| *CBFB* | Chromatin & TFs | — | KMT2D (0.27), KMT2C (0.23) | KMT2D (0.14), ARID1A (0.13) |
| *BRD2* | Chromatin & TFs | — | KRAS (1.00) | KRAS (0.50), EP300 (0.28) |
| *PRMT6* | Chromatin & TFs | — | KMT2D (0.44), KMT2C (0.37) | KMT2D (0.45), KMT2C (0.33) |
| *MEIS1* | Chromatin & TFs | — | — | KMT2D (0.39), KMT2C (0.28) |
| *POLR2K* | RNA Pol II | SRC (0.40), HNRNPA2B1 (0.23) | KMT2D (0.31), KMT2C (0.26) | KMT2D (0.11), KMT2C (0.08) |
| *POLR2C* | RNA Pol II | SMC1A (0.31), CLTCL1 (0.25) | KMT2D (0.32), KMT2C (0.27) | — |
| *POLR2G* | RNA Pol II | POLR2E (0.31), B2M (0.19) | KMT2D (0.31), KMT2C (0.27) | — |
| *MNAT1* | RNA Pol II | TP53 (0.20), MUC16 (0.16) | — | EP300 (0.11), ATM (0.10) |
| *CDKN2B* | Cell cycle/survival | — | KMT2D (0.60), EP300 (0.17) | CDKN2A (0.60), SMAD4 (0.10) |
| *PPP1R13L* | Cell cycle/survival | — | TP53 (1.00) | TP53 (0.83), TP63 (0.17) |
| *RFC2* | Cell cycle/survival | KMT2C (0.29), LRP1B (0.24) | TP53 (0.70), NBN (0.08) | — |
| *BNIP3L* | Cell cycle/survival | — | TP53 (0.74), HIF1A (0.26) | TP53 (0.77), CREBBP (0.23) |

### 3.10.3 The explanations replicate across runs and between PathNet and PPNet

We repeated the analysis on the 11-13 replication run (§3.1). Removing driver edges again moved candidates down in 93% of cases (median +98 ranks vs −16.5 for the controls), and it exceeded all five controls in 86% of cases (P = 1 × 10⁻²³⁹). Results on PPNet (+151 vs −33; 91%) and PathNet (+188 vs −27; 87%) were similar to the main run, whereas GGNet was weaker (+14.5 vs −1; 75%). The size of each candidate's effect (driver cut minus control median) agreed closely between runs (Spearman r_s = 0.91 over 55 candidate–network pairs; Fig 7d). The leave-one-out explanations also replicated. Per-driver shares correlated between runs with a median r_s of 0.71 (GGNet), 0.83 (PathNet) and 0.77 (PPNet), and 88% of candidate–network pairs shared at least 2 of their top 3 drivers. The clearest failures were HDAC1 and ITGB1 on GGNet (none of the top 3 shared; r_s = 0.18 and 0.28), the same pairs with the smallest rank changes in §3.10.1.

The explanations also agreed between PathNet and PPNet. Of the 18 candidates recovered on both networks, 12 had the same top driver and 17 shared at least one of their top 3 drivers. GGNet's explanations rarely matched either network: the same top driver occurred in 1 of 12 candidates shared with PathNet and 0 of 11 shared with PPNet. We therefore make per-candidate claims only for drivers that are supported on PathNet or PPNet and that replicate across runs.

### 3.10.4 Case studies

`[TBD-REF]` marks biological statements that still need a citation.

EPHA2 was the only candidate recovered in all 18 configurations, and removing its driver edges lowered it more than the controls on every network (median +43 vs −11 ranks on GGNet, +13 vs −2 on PathNet and +71 vs −14 on PPNet). On PPNet, 47% of the drop came from PIK3CA, followed by PIK3R1 (15%; Fig 7c). This is consistent with EphA2 signalling through PI3K–AKT `[TBD-REF]`. The top driver differed between networks, however: CTNNB1 on PathNet and JAK1 on GGNet.

ITGB1, recovered in 17 configurations, is the counter-example. Removing its driver edges moved it only 1 to 12 ranks (median per network), and on PathNet this exceeded all controls in only 27% of cases. ITGB1's high rank is therefore not explained by its driver neighbours. Its small leave-one-out support came from PIK3CA and PTEN on PathNet and PPNet.

PPP1R13L, which encodes iASPP, rested almost entirely on TP53 and TP63 on PPNet (83% and 17% of the drop). Removing its driver edges moved it down by a median of 806 ranks, against +1 for the controls. iASPP binds and inhibits p53 and p63 `[TBD-REF]`, so this support matches a known interaction. On PathNet, whose only driver edge for PPP1R13L is TP53, removing that edge did not lower it more than the controls did (§3.10.1).

CDKN2B rested on CDKN2A on PPNet (60% of the drop under leave-one-out). The two genes lie next to each other at 9p21 and are often co-deleted `[TBD-REF]`. However, removing all of CDKN2B's driver edges on PPNet did not lower it (§3.10.2). On PathNet, its support came instead from KMT2D (60%) and EP300, and removing all driver edges moved it down by a median of 435 ranks (vs −63 for the controls).

For CBFB, the drop under driver removal was large on both PathNet (+92 vs −22 ranks) and PPNet (+318 vs −135), and its support came mainly from KMT2D and KMT2C. RUNX1, CBFB's binding partner and a labelled driver, contributed only 3% of the drop on each network (10th of 52 driver neighbours on PPNet and 5th of 20 on PathNet). The model's support for CBFB therefore does not run through the CBFB–RUNX1 complex.

The class I histone deacetylases HDAC1 and HDAC2 were the most consistently recovered chromatin regulators. HDAC1 was a consensus candidate in 17 of 18 configurations and HDAC2 in 13. Most of HDAC2's support came from GGNet and PathNet: across the 12 configurations on these two networks, HDAC1 was a consensus candidate in 11 and HDAC2 in all 12. On GGNet, HDAC1 ranked 8th to 11th among unlabelled genes in five of the six configurations. In contrast, SIN3A, the scaffold of the SIN3–HDAC co-repressor complex, was a consensus candidate only on PathNet (priority at ρ = 0.2 in 4 of 5 folds; coarsening at ρ = 0.2 in 3 of 5). We therefore report HDAC1 and HDAC2 as robust candidates and SIN3A as a network-specific one. Both genes depended on their driver neighbours on PathNet (median +64 and +50 ranks vs −16 and −8 for the controls) and on PPNet (+194 and +285 vs −47 and −42). On PPNet, TP53 was the top supporting driver of both (13% and 26% of the drop), consistent with HDAC1-mediated deacetylation of p53 `[TBD-REF]`. On PathNet, HDAC1 was supported mainly by KMT2D and KMT2C, and HDAC2 by SMARCA4 and TP53. On GGNet, by contrast, both moved by only 3 and 15 ranks, and their explanations did not replicate across runs (§3.10.3).

### 3.10.5 Near known drivers, the model ranks held-out genes by proximity rather than by their features

The robust candidates depend on their driver neighbours, but this does not show whether that dependence is accurate. We tested it on the labelled genes of each test fold, whose labels the model never saw. For each test gene we computed the fraction of its neighbours that are drivers in that fold's training split, so held-out drivers were not counted. We then compared DriverJinn with the feature-only SVM (§3.9) within strata of this fraction: genes with no training-driver neighbour, and tertiles of the remaining genes. Values are means over 6 configurations × 5 folds.

On PathNet and PPNet, labels cluster in the network. The share of drivers rose from 0.21 and 0.17 among test genes with no training-driver neighbour to 0.67 and 0.74 in the top tertile, and the driver-neighbour fraction alone ranked test genes with AUROC 0.73 and 0.77. Within strata, however, DriverJinn discriminated worse than the SVM where driver neighbours were densest. In the top tertile, its AUROC was 0.69 against 0.84 for the SVM on PathNet and 0.69 against 0.80 on PPNet, and the SVM was better in every one of the 30 configuration–fold runs on both networks. Among genes with no training-driver neighbour, the two models performed similarly (0.77 vs 0.79 on PathNet; 0.82 vs 0.80 on PPNet), so DriverJinn did not fail on isolated genes. Its errors concentrated near drivers. Among held-out non-drivers, its score correlated with the driver-neighbour fraction (Spearman ρ = 0.56 on PathNet and 0.65 on PPNet, against 0.19 and 0.21 for the SVM). Of the non-drivers in DriverJinn's top 10%, 52% (PathNet) and 75% (PPNet) were in the top tertile of the driver-neighbour fraction, which holds only 12% and 9% of non-drivers; for the SVM the shares were 20% and 26%. GGNet, where labels cluster least (driver-neighbour AUROC 0.53), showed the same direction with a smaller gap (top tertile 0.77 vs 0.80).

The pattern held in the replication run. In the top tertile, DriverJinn's AUROC was 0.73 against 0.84 on PathNet and 0.72 against 0.80 on PPNet, and the SVM was better in 30 of 30 and 29 of 30 runs. Across configuration–fold runs, the gap between the two models in the top tertile correlated between the main and replication runs (Spearman ρ = 0.53–0.68).

Proximity to known drivers is therefore a real signal in this benchmark, and DriverJinn uses it without memorising labels. Every unlabelled gene keeps the same neighbours in all five folds, but which of its labelled neighbours are held out changes from fold to fold. If the model had learned the training labels through the graph, a gene would score lower in folds where more of its driver neighbours were held out. Within each gene and configuration, holding out all of a gene's driver neighbours changed its percentile among unlabelled genes by at most 0.03 in either run. For a ranker that scores genes by the fraction of their neighbours that are training drivers, the change was 0.41–0.62. DriverJinn therefore averages its neighbours' features rather than recalling their labels. Near drivers, this averaging largely replaces the gene's own features instead of adding to them, which lowers discrimination within dense neighbourhoods. It does not, however, over-count proximity. In a logistic model of held-out labels, the driver-neighbour fraction still added information beyond both DriverJinn's and the SVM's scores on PathNet and PPNet (+0.28 and +0.32 log-odds per SD; replication +0.37 and +0.38; none on GGNet), and DriverJinn's score added information beyond the SVM's on every network.

Most robust candidates lie outside the region where these errors concentrate. For each candidate, configuration and fold, we took the 25 held-out genes nearest to the candidate in DriverJinn and SVM scores and compared their odds of being drivers with the test fold's base odds. These neighbours had a median likelihood ratio of 14.6 on GGNet, 13.5 on PPNet and 7.6 on PathNet (replication 7.4, 9.3 and 6.6). This is largely because most candidates also score highly with the feature-only SVM, although few reach its top 100 (§3.9). The exceptions are four candidates with low SVM scores: PRMT6 (likelihood ratio 0.8–0.9; replication 0.6–0.7), PPP1R13L (1.3–1.4; 0.9–1.1), and BNIP3L (1.1; 0.7) and CDKN2B (1.9; 1.3) on PathNet. Held-out genes with the same scores were drivers no more often than the base rate. These genes rest on one or two driver neighbours (TP53 and TP63, or CDKN2A; §3.10.2), and their dependence on known drivers is not matched by driver-like features. We regard their nomination as weak.

## 3.11 Multi-omic profile of the robust candidates

To understand which input features distinguish the robust candidates, we compared their pan-cancer feature percentiles with those of labelled drivers, labelled non-drivers and other unlabelled genes (Fig 8). Robust candidates had higher mean mutation-frequency percentiles across the 16 TCGA cancer types than other unlabelled genes (two-sided Mann–Whitney U test, P = 0.022), with a median that lay between those of drivers and non-drivers. They did not differ from other unlabelled genes in differential methylation (P = 0.47) or differential expression (P = 0.55) (Fig 8b).

The robust candidates therefore resemble drivers mainly in their mutation frequency. Beyond that, their prioritisation appears to depend on network context rather than on a distinctive methylation or expression signature, consistent with their proximity to known drivers (§3.9) and their dependence on them (§3.10). Individual genes vary (Fig 8a): SH3GL2 and FLRT2 have consistently high differential expression and methylation percentiles, and CDKN2B has high differential expression.

![Fig 8](Downstream/plots/publication/Fig6_omic_profile.png)

**Fig 8. Multi-omic profile of the robust candidates.** (a) Percentile, among all genes, of mutation frequency, differential methylation and differential expression in each of 16 TCGA cancer types for the 24 robust candidates, grouped and coloured as in Fig 6b. The top two rows give the median for labelled drivers and non-drivers. (b) Mean percentile over the 16 cancer types for GGNet's labelled drivers (n = 708) and non-drivers (n = 1,101), the robust candidates (n = 24) and other unlabelled genes (n = 9,350). P values, two-sided Mann–Whitney U test, robust candidates vs other unlabelled genes.

## 3.12 Summary

On HGDC's published splits, DriverJinn ranks held-out drivers well, with AUROC of 0.81–0.84 and AUPRC of 0.73–0.80 across 18 configurations, and it places canonical drivers at the top of every fold. It does not, however, outperform existing methods on these splits: SCIS-CDG, HGDC and an SVM achieve higher AUPRC on every network, and DriverJinn is comparable to EMOGI, ChebNet and MTGCN.

The model's pathway attention does not explain its predictions. In the hybrid mode the curvature-named pathways all use the same edges, the weights are close to uniform, driver–non-driver differences do not replicate, and removing a gene's highest-weighted pathway affects its score no more than removing its lowest-weighted one on PPNet and PathNet. What the network does contribute is clearer from the candidates themselves. Compared with a feature-only SVM, DriverJinn nominates largely different genes, and the genes only it nominates lie next to known drivers far more often than expected for their degree. However, these genes are not more enriched for unlabelled cancer genes than the SVM's candidates, and network propagation alone does not reproduce them. The trained model confirms that these candidates depend on their known-driver neighbours. Removing a candidate's edges to labelled drivers lowered its rank in 95% of cases, and by more than removing the same number of non-driver edges in 90%. Each candidate's support rests on a few recurrent drivers, chiefly KMT2D and KMT2C, PIK3CA and TP53, and these explanations replicate across independently trained runs and between PathNet and PPNet, though not on GGNet.

Performance depends mainly on the choice of network, whereas the Schur elimination strategy and ratio have at most small effects. Raw candidate lists are biased toward long genes and network hubs. After each gene is ranked only against genes of similar length and degree, consensus candidates remain enriched for unlabelled CGC genes in 15 of 18 configurations. They concentrate in integrin adhesion, RTK signalling, chromatin regulation, RNA polymerase II and cell-cycle functions. Only 13 of the 24 robust candidates were recovered again in an independently trained replication run, including EPHA2, ITGB1 and HDAC1. These are computational predictions and have not yet been tested experimentally.

---

### Supplementary Fig S1

![Fig S1](Downstream/plots/publication/FigS1_training.png)

**Supplementary Fig S1. Inner-validation metrics during training (reference configuration).** (a) AUROC, (b) AUPRC, (c) NDCG@50 and (d) Precision@50 on the 15% inner-validation split of each training fold. Grey lines are folds, blue the mean, shaded band ±1 SD; curves end at early stopping.

### Supplementary Table S1

**Supplementary Table S1. Component ablations (random elimination, ρ = 0.2).** Each variant changes one component of the full model and keeps every other setting, including hyperparameters and HGDC splits. Values are mean ± SD over the five test folds. ΔAUPRC is the mean paired difference from the full model, with the P value of a two-sided paired t-test over folds (uncorrected). AUPRC is average precision. Attention modes are defined in Methods S4.1. "Standard" still splits edges by curvature sign (S4.4) but does not use curvature in the attention scores. The full model was trained in a separate batch from the variants.

| Network | Variant | AUROC | AUPRC | NDCG@50 | ΔAUPRC (P) |
|---|---|---|---|---|---|
| GGNet | Full model (hybrid) | 0.813 ± 0.020 | 0.751 ± 0.017 | 0.890 ± 0.037 | — |
| GGNet | No contrastive augmentation | 0.806 ± 0.019 | 0.740 ± 0.019 | 0.868 ± 0.013 | −0.011 (0.02) |
| GGNet | No curvature features | 0.803 ± 0.025 | 0.750 ± 0.027 | 0.898 ± 0.038 | −0.001 (0.91) |
| GGNet | Attention: standard | 0.817 ± 0.016 | 0.756 ± 0.017 | 0.899 ± 0.050 | +0.004 (0.50) |
| GGNet | Attention: edge_feature | 0.819 ± 0.017 | 0.752 ± 0.017 | 0.893 ± 0.027 | +0.001 (0.90) |
| GGNet | Attention: bias | 0.818 ± 0.019 | 0.758 ± 0.022 | 0.884 ± 0.034 | +0.007 (0.45) |
| GGNet | Attention: gated | 0.807 ± 0.040 | 0.740 ± 0.037 | 0.875 ± 0.028 | −0.011 (0.46) |
| PathNet | Full model (hybrid) | 0.822 ± 0.018 | 0.781 ± 0.037 | 0.857 ± 0.057 | — |
| PathNet | No contrastive augmentation | 0.813 ± 0.013 | 0.759 ± 0.037 | 0.804 ± 0.076 | −0.022 (0.05) |
| PathNet | No curvature features | 0.824 ± 0.019 | 0.781 ± 0.032 | 0.847 ± 0.056 | −0.001 (0.92) |
| PathNet | Attention: standard | 0.835 ± 0.025 | 0.801 ± 0.035 | 0.887 ± 0.043 | +0.019 (0.44) |
| PathNet | Attention: edge_feature | 0.831 ± 0.022 | 0.796 ± 0.032 | 0.869 ± 0.043 | +0.015 (0.46) |
| PathNet | Attention: bias | 0.838 ± 0.024 | 0.806 ± 0.025 | 0.899 ± 0.033 | +0.025 (0.24) |
| PathNet | Attention: gated | 0.829 ± 0.023 | 0.793 ± 0.028 | 0.870 ± 0.020 | +0.011 (0.58) |
| PPNet | Full model (hybrid) | 0.828 ± 0.031 | 0.762 ± 0.048 | 0.859 ± 0.065 | — |
| PPNet | No contrastive augmentation | 0.823 ± 0.042 | 0.764 ± 0.058 | 0.876 ± 0.056 | +0.002 (0.91) |
| PPNet | No curvature features | 0.826 ± 0.030 | 0.771 ± 0.039 | 0.886 ± 0.051 | +0.009 (0.41) |
| PPNet | Attention: standard | 0.836 ± 0.024 | 0.785 ± 0.032 | 0.895 ± 0.038 | +0.023 (0.14) |
| PPNet | Attention: edge_feature | 0.824 ± 0.031 | 0.769 ± 0.034 | 0.903 ± 0.038 | +0.007 (0.41) |
| PPNet | Attention: bias | 0.832 ± 0.028 | 0.778 ± 0.035 | 0.897 ± 0.035 | +0.016 (0.10) |
| PPNet | Attention: gated | 0.818 ± 0.051 | 0.756 ± 0.077 | 0.855 ± 0.107 | −0.006 (0.77) |

---

## Drafting notes (delete before submission)

**Hybrid pathways are not curvature-split (2026-11-23)**

- `model/message_passing.py:184` filters edges by curvature only in `standard` mode. Under `hybrid` (every main and replication result), the "positive", "negative" and "both" pathways all run on the full edge set and differ only in initialisation. §3.5 was rewritten accordingly (option A): no curvature-direction claims; masking results filled in; attention is reported as not faithful. MANUSCRIPT, DISCUSSION, MODEL_MATH and README were updated to match.
- Only the `attn_standard` ablation checkpoints really split edges (at the median, not at 0). Extracting their attention would be the honest test of the curvature hypothesis, if ever needed (option B, not run).
- §3.5 masking numbers verified 2026-11-23 by rerunning `Downstream/mask_analysis.py` (within-gene r_s 0.33 / −0.08 / −0.03 and top- vs lowest-weighted 72% / 49% / 51% on GGNet / PPNet / PathNet; max mean AUROC drop 0.008; worst fold −0.036). The per-group "drop negative curvature narrows the driver gap" result was dropped, because the groups are interchangeable.
- Analysis scripts moved from session scratchpads into `Downstream/`: `attn_analysis.py` (optional 2nd arg = attention dir; outputs in `pathway_attention_analysis_1016/`, `_1113/`), `mask_analysis.py`, `svm_candidates.py`, `neighbourhood_check.py`, `propagation_check.py` (outputs in `baseline_rankers/`), and `length_adjusted_replication.py` (outputs in `length_adjusted_1113/`). Only `mask_analysis.py` was rerun from the new location.
- §3.1 counts filled from HGDC's split files: labelled 1,809 / 1,299 / 1,742; driver share 39% / 46% / 41% (GGNet / PathNet / PPNet). README's and the old text's 1,301 for PathNet was wrong.

**Neighbour-explanation story (2026-11-19)**

- **Interpretability centerpiece is now §3.10** (each candidate explained by the known drivers near it), replacing attention. §3.5 stays as the negative result that motivates it; §3.9 is the correlational setup. Old §3.10 (HDAC1/HDAC2) is folded into §3.10.4; §3.11 and §3.12 keep their numbers.
- **Figures:** new Fig 7 (`Fig7_neighbours`, qmd chunk `fig7-neighbours`) is cited before the multi-omic figure, so old Fig 7 (`Fig6_omic_profile`) is now Fig 8 in the text. §3.11 references and caption are updated; the file is not yet renamed.
- **§3.10 numbers (2026-11-23)** come from `Downstream/neighbour_ablation_summary.py` (run from the repo root), which reads `neighbour_ablation_1016/` (main) and `neighbour_ablation_1113/` (replication) and writes `Downstream/neighbour_ablation_summary/` and Table 5 (`plots/publication/tables/neighbour_support.csv`). Fig 7 reads those CSVs.
- **§3.10.4 needs citations** at each `[TBD-REF]`: EphA2–PI3K/AKT signalling; iASPP binding p53/p63; CDKN2A/CDKN2B co-deletion at 9p21; HDAC1 deacetylation of p53.
- **Caveat worth a Methods sentence:** "rank change" depends on where the candidate sits in the ranking; hubs near the top (ITGB1, HDAC1 on GGNet) move few ranks. A score-based or percentile-based version would be a reasonable reviewer request.
- **Done 2026-11-23:** Abstract, §1.4 contribution 1 and Discussion §4.3 now present the per-candidate driver explanation as the interpretability contribution. Same caveat as §3.9: "labelled driver" includes test-fold drivers.

**Figure placement and renumbering (2026-11-17)**

- **Figures are now numbered in order of first citation,** which the previous draft violated: §3.3 cited Fig 3 before §3.4 cited Fig 2. A new §3.5 (pathway attention, `[TBD-ATTN]`) was also inserted after §3.4. Old → new figures, and the file each currently lives in:

  | New | Old | File | Change needed in `publication_figures.qmd` |
  |---|---|---|---|
  | Fig 1 | Fig 1 | `Fig1_performance` | none |
  | Fig 2 | Fig 3 (a, b, d) | `Fig3_robustness` | drop panel c; reletter old d→a, b→b, a→c (order of citation in text) |
  | Fig 3 | Fig 2 | `Fig2_ranking` | rename file only |
  | Fig 4 | — | — | new pathway-attention figure (`[TBD-FIG]` in §3.5; panel d from `mask_analysis.py`) |
  | Fig 5 | Fig 4 | `Fig4_bias` | rename file; relabel axes (see below) |
  | Fig 6 | Fig 3c + Fig 5 | `Fig5_candidates` | add old Fig 3c as panel a; reletter a→b, b→c, c→d |
  | Fig 7 | Fig 6 | `Fig6_omic_profile` | rename file only |

- **Sections renumbered:** old §3.5–3.10 are now §3.6–3.11. MANUSCRIPT.md and DISCUSSION.md only cite §3.2, which is unchanged. The "Earlier revision" notes below use the **old** section numbers.
- **Label fixes for the qmd:** Fig 5a/5b axes say "PPI degree", but GGNet is not a PPI network; use "Network degree". Fig 5a says "Spearman ρ" while the text uses r_s, and Figs 2a, 2b and 5d label the elimination ratio "r=0.1" while the text uses ρ. Pick one notation for both.
- **Captions to verify against the qmd:** (i) Fig 2c outlined cells = the test fold of that gene (one per row, as plotted); (ii) Fig 6c dark edges = edges between two robust candidates; (iii) Fig 5b quintiles are defined over drivers, and it's unclear which non-drivers enter each quintile's AUROC (see the old §3.5 note below); (iv) Fig 6d shows all pathways with FDR < 0.05; (v) Fig 6a's legend lists Tier 1/Tier 2/Non-CGC colours, but every bar is grey. Drop the legend or colour the bars.
- **[Shyr 2014]** now cites [67], which is already in the MODEL_MATH.md list.

**Carried over from the previous draft**

- **Ablations done (2026-11-23):** end of §3.3 and Supplementary Table S1. Source: `model_results_ablation-2026-11-20/` (`run_ablation_array.sh`); the full-model rows are the 10-16 `*_random_r0.2` folds, which were not retrained alongside the variants. Not run: λ sensitivity, Ollivier vs Forman curvature. `AUPRC_trapz` reads 0.0 in the ablation CSVs because the cluster's `DriverGenePredictor.py` was stale; the table uses average precision only.
- **AUPRC flavour:** Table 1 reports average precision; Table 2 reports trapezoidal AUPRC to match the published baselines. Both are stated in the captions.
- **MRR** is computed (`*_combined_metrics.csv`) but omitted; it is near-degenerate on a 39–46%-positive test set. §1.4 item 5 no longer mentions it, and MODEL_MATH §2.6 now lists only the reported metrics.
- **Fig 6b vs §3.8 counts:** totals come from `Downstream/plots/publication/tables/robust_candidates.csv` (adjusted, FLAGS removed). The 190-gene KEGG query comes from `length_adjusted/consensus_counts.csv` (`configs_flags ≥ 3`, non-CGC); check against the notebook's printed `KEGG query:` line.
- **Fig 6 caption** says "24 unlabelled genes"; these include CBFB (CGC Tier 1, unlabelled by HGDC) and ITGB1 (Tier 2). Text and caption agree.
- **§3.10 (HDAC1/HDAC2)** uses adjusted values only; the README's SIN3A ranks ("PathNet 6–47") are raw and should not be cited here.
- **Pathway-attention analysis:** resolved 2026-11-18; see the block below.

**Interpretability revision (2026-11-18)**

- **Main run confirmed:** `model_results_2026-10-16` remains the source of every table and figure. The tuned rerun, `model_results_2026-11-13`, is now the "replication run" (§3.1), used only for reproducibility in §3.5 and §3.8. Methods needs one paragraph describing it: Optuna search on the inner-validation AP of fold 1, never touching the test fold, plus the tuned values from `run_model_array.sh`.
- **Checkpoint/score mismatch resolved.** `train_model.main` never passed `--aggregation` to `train_single_fold`, so every run used `aggregation='add'` despite `--aggregation max`. **Methods and MODEL_MATH must say `add`.** MODEL_MATH Table S-hparams is already fixed. With `add`, all 90 checkpoints reproduce their saved scores (r_s ≥ 0.99999). The CLI now defaults to `add`, and the flag is passed through.
- **§3.5 rewritten** from planned content to results, and again on 2026-11-23 (see the block at the top). Attention is reported as tested and found not faithful; it reveals no mechanism.
- **Open: `[TBD-FIG]` (Fig 4).** Masking is done (`Downstream/pathway_masking_1016/`, analysed by `Downstream/mask_analysis.py`).
- **New §3.9 and Table 4** (SVM vs DriverJinn candidates, driver-neighbour enrichment, personalised PageRank). Old §3.9–3.11 are now §3.10–3.12. Scripts are now in `Downstream/` (`svm_candidates.py`, `neighbourhood_check.py`, `propagation_check.py`); outputs in `Downstream/baseline_rankers/`.
- **§3.10.5 (added 2026-12-04):** sources are `Downstream/proximity_shortcut.py` (strata), `proximity_memorisation.py` (within-gene label-memorisation test; gene × config fixed effects, 200-sample gene bootstrap; the 15% inner-validation split is rebuilt as in `load_hgdc_splits`, seed 42) and `proximity_calibration.py` (logistic model with SEs clustered by fold; candidate likelihood ratios from the 25 nearest held-out genes in z-scored DriverJinn/SVM score space, with a +0.5 smoothing). Outputs are in `Downstream/proximity_shortcut_1016/` (main) and `_1113/` (replication). Likelihood ratios near 14.6 (GGNet), 13.5 (PPNet) and 11 (PathNet) are the cap reached when all 25 neighbours are drivers, so they are lower bounds. The section was revised the same day: the first draft claimed the candidates share the false-positive profile, and the calibration showed that holds only for PRMT6, PPP1R13L, and BNIP3L/CDKN2B on PathNet. It uses training-split drivers only. Strata tertiles are computed per fold. The SVM matches `svm_candidates.py`, with the scaler fitted on all genes. Still to decide: whether §3.12, the Abstract and DISCUSSION should carry the false-positive caveat for the candidates; and whether to add a supplementary figure (AUROC by stratum, DriverJinn vs SVM, both runs).
- **§3.9 caveat:** the driver-neighbour fraction counts all labelled drivers, including test-fold drivers the model did not train on in that fold. This is fine as a description of network context, but a stricter version would count only each fold's training drivers. Do it if a reviewer is likely to ask.
- **§3.9 Jaccard for the SVM** is against DriverJinn's network-level candidate set (≥ 3 of 6 configurations). Against single configurations, the median Jaccard index is similar (0.16 / 0.04 / 0.03).
- **§3.8 replication:** the replication run's robust list comes from `Downstream/length_adjusted_replication.py` (runs `length_adjusted_candidates.py` on 11-13); output in `Downstream/length_adjusted_1113/`.
- **§3.5 test:** driver vs non-driver comparisons use a two-sided Mann–Whitney U test per configuration on test-fold labelled genes. Counts of significant configurations are not corrected for multiple testing, and configurations share genes, so they are not independent. State this in the Fig 4 caption or Methods.

**Baseline comparison (2026-11-17)**

- **Table 2 source:** `baseline_comparison/results/summary.csv` and `pairwise.csv` (run 2026-11-04 to 11-07; SCIS-CDG on the HPC). DriverJinn rows are `random_r0.2` from `model_results_2026-10-16`, recomputed by `run_comparison.py`. `baseline_comparison/` is gitignored, so the script and results are not in the repo; consider committing them for reproducibility.
- **Framing decided (2026-11-17): interpretability.** DriverJinn is mid-pack and loses to SCIS-CDG in 15/15 folds, so Abstract, Introduction and Discussion must not claim state-of-the-art accuracy. Refined 2026-11-18: interpretability now means testing what the model's explanations do and don't show (§3.5, §3.9), not presenting attention as a mechanism.
- **"Comparable to EMOGI/ChebNet/MTGCN"** is based on paired fold differences being within their SDs (n = 5); no formal test was run. Add a paired test if a reviewer is likely to push.
- **References added:** GCN [69] Kipf & Welling, ChebNet [70] Defferrard *et al.*, SVM [71] Cortes & Vapnik; GAT was already [24]. Appended to the MODEL_MATH.md list; renumber into citation order before submission.
- **Published vs re-run, checked against HGDC Table 2 and SCIS-CDG Table 1.** HGDC and SCIS-CDG match (≤0.002 and ≤0.006). SCIS-CDG's paper averages 10 × 5-fold CV and we used repeat 0 only, so it's an approximate check. Other deviations: (a) SVM, explained in §3.2; the scoring reason comes from the comment in `run_comparison.py:92`, so confirm it against HGDC's code before submission. (b) GCN, GAT and ChebNet differ between the two papers themselves, because SCIS-CDG retrained every GNN with 3 layers (300/100/1). Our values follow HGDC's settings, and ChebNet sits closer to HGDC's numbers (GGNet AUPRC 0.734 vs 0.713) than to SCIS-CDG's (0.777). (c) MTGCN on GGNet matches SCIS-CDG (0.749 vs 0.753) but not HGDC's 0.536. A reviewer may ask why the baselines differ from one of the two papers; one sentence in Methods (settings follow HGDC's README) covers it.
- **Tuned-hparam rerun (2026-11-13)** was not run through the comparison, but its mean AUPRC gain (+0.004) is far smaller than the gaps to SCIS-CDG, HGDC and the SVM (0.03–0.08), so it is unlikely to change the ranking.

**Earlier revision (old section numbers)**

- **§3.3 claim corrected.** The old text said strategies differ by "at most 0.02 AUPRC" and that this is "smaller than the fold-to-fold SD of every configuration". PathNet spans 0.779–0.804 (0.025), which exceeds several PathNet SDs (e.g. 0.023). Random elimination is also lower on PathNet at both ratios. Paired fold-level tests since run (`Downstream/strategy_paired_test.py`, 2026-12-09): Friedman p ≥ 0.26 on every network; PathNet random-vs-others paired t p ≥ 0.28, random lower in only 2–3/5 folds. §3.3 now reports "no detectable effect".
- **§3.10 claim corrected.** "EPHA2, ITGB1 and HDAC1 are recovered on all three networks" was too broad: many Table 3 genes appear on all three. Now says "at least five configurations on every network", matching §3.7.
- **Spearman symbol** changed from ρ to r_s in §3.5 to avoid clashing with the elimination ratio ρ.
- **§3.5 AUROC by degree:** the old wording ("AUROC for drivers in the lowest-degree quintile") implied a single-class AUROC. Now "computed within the lowest-degree quintile"; confirm that is what the code does.
- **§3.1 counts:** resolved 2026-11-23 (per-network labelled and driver counts now stated).
- **§3.6 causal language softened** ("therefore partly driven by" → "suggests").
- **§3.9 multiple testing:** P = 0.022 is one of three tests and would not survive Bonferroni (0.066). Either report corrected P-values or frame the mutation-frequency result as suggestive.
