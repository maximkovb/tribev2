# Does a Simulated Brain Predict Virality?
### A Stage‑2 experiment design for testing Tribe V2 as a content‑performance predictor

**Purpose.** Tribe V2 turns a clip into a *simulated* fMRI response. This protocol tests, empirically and honestly, whether features derived from that simulated brain response carry real, *incremental* information about how content performs with a real audience — and if so, which brain systems carry it.

**Framing.** Tribe V2 is Stage 1 (fixed, off‑the‑shelf). Everything below is Stage 2: the dataset, the neural‑feature extraction, the supervised head, and — most importantly — the controls that decide whether the "brain" step is doing any work at all.

---

## 1. The one question that matters

Anyone can fit `Tribe features → views` and report a positive correlation. That result is almost meaningless on its own, because Tribe's *inputs* are already powerful pretrained embeddings (Llama‑3.2‑3B, DINOv2, V‑JEPA 2, Wav2Vec‑BERT). If those raw embeddings predict engagement just as well, then the brain‑simulation step adds nothing and you should throw it away and use the encoders directly.

So the real hypothesis is about **incremental value**:

- **H1 (primary):** Neural features from Tribe V2 predict population‑level engagement *beyond* what (a) content/creator metadata and (b) Tribe's own raw input embeddings already predict.
- **H0 (null):** Once you control for metadata and raw embeddings, Tribe's neural features add no out‑of‑sample predictive value.
- **H2 (mechanistic):** The predictive signal concentrates in *reward / value / self‑relevance / memory* systems (as neuroforecasting theory predicts), not in early sensory cortex.

The entire design is built to give a clean yes/no on H1, with H2 as the interpretability payoff. **If H1 fails, that is a real and useful result** — it tells you to build the directly‑supervised model instead and drop the neuroscience framing.

---

## 2. Dependent variable: define "performance" carefully

Absolute view/like counts are the wrong target — they mostly measure *distribution* (how many people were shown the content), not the content itself. Model the content's intrinsic pull by using **exposure‑normalized engagement**:

| Signal | Definition | Notes |
|---|---|---|
| Share rate | shares / views | Closest proxy to "virality"; sharing is what the Falk/Scholz brain‑virality work modeled. **Primary target.** |
| Completion / avg watch % | watch‑time / (views × length) | Best proxy for held attention; may need Creator‑Studio access. |
| Like rate, comment rate | likes/views, comments/views | Secondary engagement facets. |
| Save/bookmark rate | saves / views | Strong "value" signal where available. |

**Transformations.** Engagement is heavy‑tailed → model `log(rate)` or rank‑transform. Fit a **composite** target (first principal component of the rate table) *and* the individual rates.

**Two complementary formulations:**
1. **Regression** on log‑rate (absolute prediction).
2. **Within‑group ranking** — predict which clip out‑performs, *among clips from the same creator*. This directly matches the real product use case ("which of my 3 variants wins?") and is far more robust to distribution confounds (see §3).

> **Commercial metrics (conversion rate, CTR, ROAS, brand lift, …) are deliberately excluded here.** They live further down the funnel with far heavier confounds and are the *last* tier — see **§12 / Phase 4**, which is hard‑gated behind validating the content‑engagement signal first.

---

## 3. Confounds — where studies like this live or die

If you skip this section you will "predict virality" by secretly learning creator fame. Each confound needs an explicit control:

| Confound | Why it fakes a result | Control |
|---|---|---|
| **Creator reach / fame** | Big accounts get more of everything | Use rates, not counts; **within‑creator design**; follower count as covariate |
| **Algorithmic amplification** | Platform decides exposure, not the brain | Condition on impressions/exposure where the API provides it; rates |
| **Topic / trend** | Trending topics spike regardless of content | Topic embedding as covariate; stratify sampling by topic |
| **Recency / seasonality** | Older posts accrue more views | Measure engagement at a **fixed content age** (e.g. rate at 30 days); temporal split |
| **Length** | Duration drives both watch metrics and Tribe features | Duration covariate in every model |
| **Production style** | A creator's fixed style correlates with their baseline audience | Within‑creator design absorbs this cleanly |
| **Duplicates / re‑uploads** | Leak identical content across splits | Perceptual‑hash dedup before splitting |

**The single most powerful control is the within‑creator design:** comparing pieces from the *same* account holds audience size, style, and baseline reach roughly constant, isolating the content effect. Prioritize creators with many posts.

---

## 4. Data collection

**Sources (in priority order):**
1. **YouTube long‑form** — richest metadata (Data API), and the *closest match to Tribe's training domain* (narrative video/audio). Best place to first see a signal.
2. **YouTube Shorts** — same API, tests the short‑form **domain gap** against long‑form.
3. **TikTok / Reels** — the true target domain and the *largest* domain gap from Tribe's training data (Friends/films). Harder access; add in Phase 2.
4. **Ads / matched variants** — if obtainable, campaigns with A/B creative and known performance are the gold standard for the ranking formulation.

**Sampling targets:**
- **≥ 60–100 distinct creators** (needed for grouped cross‑validation *and* within‑creator analysis).
- **≥ 15–30 clips per creator** where possible (powers within‑creator ranking).
- **Total N: ~500 for the pilot, 1,500–2,500 for the main study.** Rationale in §9.
- Span topics, lengths, and performance deciles deliberately (don't let all "viral" examples come from one niche).

**Label hygiene:** snapshot metrics at a **fixed age** per clip (e.g., 30 days post‑publish) so accrual time is constant; record follower count *at time of posting*; store raw counts *and* computed rates; dedup by perceptual hash + transcript similarity.

**Practical/ethical:** use official APIs where possible; respect platform ToS and rate limits; store no PII beyond public creator IDs; this is observational research on public content.

---

## 5. Stage 2A — from a simulated brain to a feature vector

For each clip, `model.predict()` returns `preds` of shape `(n_timesteps, ~20k vertices)`. Reduce that to a fixed‑length, *interpretable* vector.

**Spatial reduction (use the repo's own tooling):**
- Cortex: `utils.summarize_by_roi()` → mean activation per **HCP‑MMP** region (~180/hemisphere). Also roll up to **Schaefer 7/17 networks** (visual, somatomotor, dorsal‑attention, salience/ventral‑attention, limbic, frontoparietal‑control, default).
- Subcortex: the Harvard‑Oxford mask in `plotting/subcortical.py` → NAcc, amygdala, hippocampus, caudate, putamen, etc.

**A‑priori, pre‑registered ROIs (the primary, theory‑driven feature set).** Pre‑registering these prevents fishing across 20k vertices:

| System | Region(s) | Mechanism | Availability in repo |
|---|---|---|---|
| **Reward / value** | Nucleus accumbens (NAcc) | The flagship neuroforecasting predictor of population choice/sales | **Subcortical variant only** (see caveat) |
| **Value (cortical)** | VMPFC / mPFC | Population‑level virality & campaign success (Falk/Scholz) | Cortical ✓ |
| **Self / social relevance** | mPFC, precuneus, TPJ, angular gyrus | "Is this worth sharing / about me / about us" | Cortical ✓ |
| **Emotional arousal** | Amygdala | Salience / affective charge | Subcortical variant only |
| **Memory encoding** | Hippocampus | Memorability → durable engagement | Subcortical variant only |
| **Negative controls** | V1, A1 (early sensory) | Should be *less* predictive than value regions if H2 holds | Cortical ✓ |

> **Repo caveat that shapes the design:** the released `facebook/tribev2` checkpoint predicts the **cortical** `fsaverage5` surface. NAcc, amygdala, and hippocampus are **subcortical** and require the separate subcortical‑trained variant (`grids/run_subcortical.py`). So the single most‑cited reward region (NAcc) is **not in the default model** — plan to either train/obtain the subcortical variant or rely on the cortical value proxy (VMPFC/mPFC) in the pilot. State clearly in any writeup which model produced which feature.

**Temporal features (per ROI):** mean, SD (dynamic range ≈ arousal proxy), peak, peak‑timing, temporal autocorrelation, and slope over the clip. Also compute over a **sliding window on the first N seconds** for "hook" analysis.

**On inter‑subject correlation (ISC) — an honest limitation.** ISC (how in‑sync many brains are) is one of the best‑validated engagement predictors (Hasson, Dmochowski). Tribe predicts a *single average* subject, so **true ISC is unavailable.** Proxies to use instead, clearly labeled as proxies:
- response **magnitude** / deviation from baseline in target ROIs (stronger = more engaging),
- temporal **variability / differentiation** (flat response ≈ boring),
- output **stability** under modality‑dropout / augmentation (a weak reliability proxy).
- *Silver lining:* predicting the **average** brain actually *aligns* Tribe with **population‑level** forecasting (which is exactly what neuroforecasting does) — the averaging that loses ISC is also what suits aggregate outcomes.

**Dimensionality:** the a‑priori set is small (primary analysis). The full ROI × temporal‑stat set (~hundreds–thousands of features) is the secondary/exploratory analysis and *must* be regularized (§6) and FDR‑corrected.

---

## 6. Baseline hierarchy — the core of the experiment

Every model uses the *same* head, target, splits, and CV. Only the input features change:

| Model | Features | Question it answers |
|---|---|---|
| **B0** | Metadata only (followers, length, post‑time, topic embedding) | How much is "just distribution + priors"? |
| **B1** | **Raw Tribe *input* embeddings** (mean/temporal‑pooled Llama+DINOv2+V‑JEPA+Wav2Vec) | *The crucial control:* Tribe's inputs, without the brain mapping |
| **B2** | Tribe **neural** features (§5) | The treatment |
| **B3** | B0 + B1 + B2 | Does the brain add anything on top of everything else? |

**Win conditions:**
- Minimal: **B2 > chance** (permutation test) and **B2 or B3 > B0**.
- **The real bar: B3 > (B0 + B1)** — i.e., neural features add out‑of‑sample signal *over Tribe's own inputs plus metadata*, with a bootstrap CI on ΔSpearman excluding 0.
- Strong: the above **plus** within‑creator ranking clearly beats baseline **plus** H2 holds (value/memory ROIs carry more weight than early sensory).

Be candid up front: **B1 is a high bar and the brain step may not clear it.** That is precisely the question worth answering.

---

## 7. Stage 2B — models

- **Primary: regularized linear** (ridge / elastic net). Interpretable, robust at modest N, and the standard tool in the neuroforecasting literature (which finds signal with n≈20–40 *people*; here N = number of *clips*, which you control).
- **Secondary: gradient‑boosted trees** (LightGBM/XGBoost) or a small MLP for nonlinearity — only under nested CV, only after the linear result is in.
- Same estimator family across B0–B3 so comparisons are apples‑to‑apples.

---

## 8. Validation — leakage is the silent killer

- **Unit = clip; N = number of clips.**
- **Grouped K‑fold by creator** — the same creator (and any near‑duplicate) must never span train/test, or you leak style/audience identity.
- **Nested CV** for hyperparameters (outer = evaluation, inner = tuning) to avoid optimistic bias.
- **Temporal hold‑out** variant: train on older content, test on newer, to simulate deployment and defeat trend leakage.
- **Pre‑register** the primary target, the a‑priori ROI set, and the primary metric before touching test folds.

---

## 9. Statistics

- **Metrics:** out‑of‑sample **Spearman** ρ (robust to heavy tails; standard here) and R² for regression; **Kendall's τ / NDCG / within‑group pairwise accuracy** for ranking; AUC for the secondary top‑decile "viral" classifier.
- **Incremental test (the headline):** ΔSpearman / ΔR² of B3 over (B0+B1), with **bootstrap over clips *and* over creators** for the CI; report **partial correlation** of Tribe features controlling for baselines.
- **Permutation test:** shuffle labels (respecting creator groups) → null distribution for every metric → clean p‑values for "beats chance."
- **Power:** neuroforecasting effect sizes are *modest*; assume out‑of‑sample ρ ≈ 0.2–0.4 *if it works*. Detecting ρ=0.25 vs 0 at 80% power / α=.05 needs ≈120 clips; the **incremental** effect is smaller, so target **≥500 analyzable clips (pilot)** and **1,500–2,500 (main)** across **≥60 creators** to support grouped CV + within‑creator analysis.
- **Multiple comparisons:** primary analysis = the small pre‑registered ROI set (no correction needed); exploratory per‑ROI maps → **FDR (Benjamini‑Hochberg)**.
- **Internal‑validity checks:** (a) early sensory (V1/A1) should under‑perform value/memory ROIs if H2 holds; (b) a **scrambled‑ROI** control (shuffle the region→feature mapping) should collapse to chance.

---

## 10. Phased plan with go/no‑go gates

**Phase 0 — Pilot (cheap, fast).** ~300–500 YouTube long‑form clips, ~20 creators, within‑channel pairs. Cortical model only (VMPFC/mPFC value proxy — no subcortical yet). Fit B0/B1/B2, linear only. **Gate:** does B2 beat chance *and* is there *any* hint of B2 over B1? If flatly no → stop and reassess before spending on scale/subcortical.

**Phase 1 — Main study.** 1,500–2,500 clips, ≥60 creators, grouped nested CV, full B0–B3, pre‑registered ROIs, permutation + bootstrap. Add the **subcortical variant** to unlock NAcc/amygdala/hippocampus. **Gate:** the real bar — B3 > (B0+B1) with CI excluding 0.

**Phase 2 — Generalization.** Add Shorts/TikTok/Reels to quantify the **domain gap**; test cross‑platform transfer; run the **within‑creator ranking** use case directly; ablate temporal vs. static features.

**Phase 3 — Interpretation.** Which systems carry the signal? Does the ROI weight map match neuroforecasting priors? This is the interpretability story that would differentiate a product.

**Phase 4 — Commercial metrics (only after 0–3 succeed).** Extend from content engagement to marketing/business outcomes — conversion rate, CTR, brand lift, ROAS. Hard‑gated; full treatment in **§12**.

---

## 11. Success / kill criteria (decide these now)

- **Kill (pivot to directly‑supervised model):** B1 ≈ B2 across phases → the brain adds nothing over its own inputs.
- **Partial success:** B2/B3 beat B0 but not B1 → Tribe is a fine feature extractor but the *neuroscience* isn't pulling weight; keep the pipeline, drop the "neural" claims.
- **Success:** B3 > (B0+B1), CI excludes 0, effect replicates across the grouped folds and the temporal hold‑out.
- **Strong success:** the above + theory‑consistent ROI map (H2) + within‑creator ranking clearly useful → genuine "neural pre‑testing" product thesis.

---

## 12. Phase 4 — Commercial & marketing metrics: the last tier (hard‑gated)

**This tier comes last, by design.** Do **not** begin Phase 4 until Phases 0–3 have *established* that Tribe's neural features predict content‑level engagement with incremental validity (B3 > B0+B1). Marketing metrics sit further down the funnel and carry *more* non‑content confounds; layering them onto an unvalidated content signal would be confounding a confound, and you'd learn nothing. **These metrics are the payoff, not the probe.**

### The funnel‑distance principle

As you move down the funnel, the **content's share of the outcome variance shrinks** and non‑creative factors take over:

```
content → attention → engagement → click → CONVERSION → revenue → retention/LTV
  (a brain model reads only the leftmost box)
```

A brain model reads the *content*. So it can plausibly move *upper‑funnel* metrics on its own, and can only touch *lower‑funnel* ones (conversion, ROAS) **when you hold the rest of the funnel constant** and measure the creative's *marginal* contribution (see "creative‑controlled measurement" below).

### Metric tiers (ordered by distance from content / confound load)

**Tier A — Upper funnel (closest to content; validate these first):**

| Metric | Definition | Neural rationale | Confounds to control |
|---|---|---|---|
| Thumb‑stop / scroll‑stop rate | stops in first ~1s / impressions | Salience & attention networks | Placement, length |
| View‑through / completion rate | watch‑time / (views × length) | Sustained response magnitude/variability | Length |
| Ad / brand recall lift | recall delta vs control | **Hippocampus — memory encoding** (one of the more defensible links) | Exposure frequency, brand familiarity |
| Click‑through rate (CTR) | clicks / impressions | Reward anticipation (NAcc) + attention | Thumbnail/headline, placement, audience |

**Tier B — Mid/lower funnel (the requested targets; require the creative‑controlled design):**

| Metric | Definition | Neural rationale | Confounds to control |
|---|---|---|---|
| **Conversion rate (CVR)** | conversions / clicks (or / impressions) | **Value system (VMPFC/mPFC) + reward (NAcc)** — see evidence below | Offer, price, landing page, audience, bid, attribution window |
| Purchase‑intent lift | survey delta | Value system | Brand, price |
| Add‑to‑cart / lead‑form rate | mid‑funnel action / clicks | Reward/value → intent | Same as CVR |
| Cost per acquisition (CPA/CPC) | spend / action | Derived, auction‑mediated | Bidding, competition, budget |

**Tier C — Business outcomes (beyond the reliable envelope; report, don't promise):**

| Metric | Why it's out of reach for a content model |
|---|---|
| ROAS | Everything in Tier B *plus* margin and pricing |
| Retention / churn / LTV | Driven mostly by the **product**, not the creative — explicitly out of scope |

### The one methodological key: creative‑controlled measurement

Real‑world CVR is dominated by the offer, price, landing page, targeting, and auction — **not** the creative. To make conversion a *fair* target for a content model, isolate the creative's marginal effect:

- **Same funnel, swap only the creative.** A/B (or multivariate) creative tests where offer, landing page, audience, and bid strategy are fixed and *only the ad creative varies*. The model then predicts the **ranking of creatives within a fixed funnel** — precisely the "which variant converts better" product question, and the commerce extension of the within‑creator design from §3.
- **Ground‑truth with incrementality, not last‑click.** Platform‑reported conversions are attribution‑biased (view‑through vs click, retargeting cannibalization). Where possible use **geo‑lift / holdout / conversion‑lift** experiments as the label so you measure the *causal* creative contribution.
- **Fix** the attribution window and seasonality; **normalize** spend/exposure.

### Why conversion is *mechanistically* the strongest eventual target

Ironically, the core neuroforecasting literature was often about *purchasing*, not virality: Knutson et al. (NAcc/insula/MPFC predict individual purchases — the "SHOP" task), Genevsky & Knutson (NAcc predicts population‑level crowdfunding), Falk et al. (VMPFC predicts population campaign response — a conversion‑like behavior), Venkatraman et al. (fMRI predicts ad sales elasticity). So the **reward/value → purchase** link is arguably *better established* than reward → share. The catch is entirely practical: clean, creative‑controlled conversion data with incrementality ground truth is the hardest to obtain — which is exactly why it comes last.

### Phase‑4 success criteria

- Within a fixed funnel, the model **ranks creatives by CVR** above the B0+B1 baseline, bootstrap CI excluding 0.
- Signal **strengthens up the funnel** — attention/recall/CTR predicted better than raw CVR. This gradient is the tell that the mechanism is real; a *flat or inverted* gradient means you're fitting funnel confounds, not content.
- Value/reward ROIs carry the CVR signal; early sensory does not (H2 extended to commerce).

---

## 13. Compute & practical notes

- Stage‑1 feature extraction is **GPU‑heavy** (Llama‑3.2‑3B, V‑JEPA‑g, Wav2Vec‑BERT, DINOv2). Cache aggressively — the repo already caches features per clip. Budget per‑clip GPU‑minutes × N; a 2k‑clip study is very feasible on a single modern GPU over days, trivial on a small cluster.
- **License:** code/weights are **CC‑BY‑NC 4.0** — fine for this research; a commercial product needs a separate Meta license (or a distilled, cleanly‑licensed successor model trained on Stage‑1 outputs — verify legality).
- Keep a frozen feature store (clip → embeddings, clip → ROI vector) so B0–B3 and all re‑analyses run in seconds.

---

## 14. Minimal first step (do this before anything else)

1. Pull ~200 clips from **5–10 creators with many posts each** (within‑creator pairs), snapshot rates at fixed age.
2. Run the released cortical model → `summarize_by_roi` → a‑priori cortical vector (VMPFC/mPFC/precuneus/TPJ + V1/A1 controls) + temporal stats.
3. Also mean‑pool the raw encoder features (B1) and grab metadata (B0).
4. Ridge regression, grouped‑by‑creator 5‑fold, Spearman + permutation test.
5. Read one number: **ΔSpearman of (B0+B1+B2) over (B0+B1)**, bootstrap CI.

That single number tells you whether the expensive version is worth building.
