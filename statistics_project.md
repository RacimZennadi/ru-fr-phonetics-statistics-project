```
vs.pace*1.5cm
```
# Acoustic and Neural Representations

# in a Phonetically Aligned Speech Corpus

### A Research Project in Advanced Statistics

```
vs.pace1.2cm
```
### M1 Computational Linguistics

### Université Paris

```
Academic Year 2025–
```
```
vs.pace1cm
```

## Contents

- 1 Overview and Scientific Context
- 2 Corpus Description
- 3 Data Pipeline
- 4 Feature Extraction
   - 4.1 Signal-Derived Features (Acoustic)
   - 4.2 Neural Representations.
      - 4.2.1 Whisper
      - 4.2.2 XLS-R.
- 5 Descriptive Statistics
   - 5.1 Acoustic Features.
   - 5.2 Neural Representations.
   - 5.3 Cross-Representation Comparison.
- 6 Statistical Tests
   - 6.1 Group Comparisons
   - 6.2 Inter-phoneme Distances.
- 7 Linear Mixed-Effects Models
   - 7.1 Model for Acoustic Features.
   - 7.2 Model for Neural Representations.
   - 7.3 Model Building Strategy.
   - 7.4 Comparing Representation Types.
- 8 Confidence Intervals and ROPE
   - 8.1 CIs on Acoustic Contrasts
   - 8.2 CIs on Neural Contrasts
   - 8.3 Defining the ROPE.
      - 8.3.1 Acoustic ROPE.
      - 8.3.2 Neural ROPE.
   - 8.4 ROPE Classification
- 9 Hierarchical Clustering
   - 9.1 Clustering of French Oral Vowels
   - 9.2 Consonants vs. Vowels
   - 9.3 Clustering of Speakers
   - 9.4 Determining the Number of Clusters
- 10 Technical Guidance
   - 10.1 Lobanov Normalisation
   - 10.2 Bootstrap — Level of Resampling.
   - 10.3 Adjusted Rand Index.


## 1 Overview and Scientific Context

A central question in phonetics and computational linguistics is how speech is represented
and how much of its phonological structure can be recovered from different kinds of signal
representations. Two families of representations stand in contrast here. _Signal-derived
representations_ are explicit acoustic measurements computed from the raw waveform:
formant frequencies (F1, F2, F3), duration, fundamental frequency, and spectral shape.
_Neural representations_ are dense, high-dimensional vectors extracted from the intermediate
layers of pre-trained speech models such asWhisper[8] orXLS-R[1]; these vectors are not
designed to encode any specific phonetic feature but emerge from large-scale self-supervised
or weakly supervised training.

The comparison between these two families is non-trivial. Signal-derived features are in-
terpretable and phonetically motivated but involve considerable methodological choices
(measurement method, normalisation, vowel midpoint vs. trajectory). Neural represent-
ations are opaque but capture a broader acoustic context and may encode phonological
contrasts in ways that are not accessible to classical acoustic measurements. Whether
they encode speaker-level variation, L1 interference, or phonemic contrasts more faithfully
than signal features is an open empirical question.

This project asks you to apply a full statistical analysis pipeline to a phonetically aligned
speech corpus, comparing signal-derived and neural representations along several dimen-
sions: variability, inter-phoneme distances, speaker clustering, and hierarchical phonolo-
gical structure.

## 2 Corpus Description

The corpus used in this project is the **Russian–French Interference Corpus** , deposited
on ORTOLANG and freely accessible at:

```
https://www.ortolang.fr/market/corpora/ru-fr_interference
```
The corpus contains recordings of French sentences produced by two groups of speakers:
native French speakers (L1) and native Russian speakers learning French (L2). It was
designed to investigate phonetic interference phenomena in second-language acquisition,
with a particular focus on vowel production and prosody.

This corpus was collected by linguists, meaning: excellent data, albeit in a somewhat
_creative_ format. It includes both audio recordings and alignments at the word and phoneme
levels. Integrating these data and computing all relevant representations is part of the
project pipeline that you are expected to develop🥳🥳.^1

Letndenote the number of target sentences,kthe number of repetitions per sentence
per speaker, andlthe total number of speakers. Speakers vary along two between-subject
factors:^2

- **L1 status** : L1 (native French) vs. L2 (French as a second language, L1 Russian);
- **Gender** : female (F) vs. male (M).

(^1) However, thanks to the excellent courses you have had this semester, this task should now be fairly
straightforward—and it conveniently saves me from having to design a separate project for the Professional
Skills course.
(^2) These are, of course, numbers I already know, but I would not want to deprive you of the pleasure
of demonstrating your mastery ofpandas. Moreover, your answers to the last questions I asked in class
suggest that a brief occasional refresher may be useful.


The corpus therefore follows a balanced 2 × 2 factorial design at the speaker level, crossed
with a within-speaker factor of sentence identity and a within-sentence factor of repetition.

## 3 Data Pipeline

This project involves several sequential data transformation stages: downloading raw au-
dio, extracting TextGrid annotations, computing acoustic features, extracting neural rep-
resentations, normalising features, and running statistical analyses. Each stage depends
on the outputs of the previous one. Without explicit dependency tracking, it is easy to run
stages out of order, to forget to recompute downstream stages after changing an upstream
parameter, or to lose track of which version of a feature file corresponds to which model
checkpoint. Fortunately, you now know exactly which tool to use to avoid this problem.^3

Your submission must include a fully functional pipeline that must include at least the
following stages:

1. **parse_corpus** : read the TextGrid files andmetadata.csv; extract a CSV table with
    one row per phoneme token, containing speaker ID, sentence ID, repetition index,
    phoneme label, onset, offset, duration, L1 status, and gender.
2. **extract_acoustics** : for each phoneme token, extract F1 and F2 (and optionally F3,
    f 0 , energy) at the midpoint usingPraat(viaparselmouth) oropensmile. Output:
    features_acoustic.csv.
3. **extract_neural_whisper** : for each WAV segment corresponding to a phoneme
    token, extract the hidden-state representation from a chosen layer ofWhisper(openai/whisper-
    mediumoropenai/whisper-large-v3). Output:features_whisper.npz(one vec-
    tor per token).
4. **extract_neural_xlsr** : same procedure usingXLS-R(facebook/wav2vec2-large-
    xlsr-53). Output: features_xlsr.npz.
5. **normalise** : apply Lobanov normalisation to F1/F2; apply PCA or UMAP to the
    neural representations to reduce them to a common dimensionality (e.g.d = 2
    for visualisation,d= 50for clustering). Output: features_acoustic_norm.csv,
    features_whisper_pca.npz,features_xlsr_pca.npz.
6. **analyse** : run the statistical analyses. Scripts in this stage read from the outputs of
    normaliseand write figures and tables toresults/.

All tunable parameters ( _e.g._ which Whisper layer to use, the maximum formant frequency
for LPC analysis) must be stored as parameters, so that changing a parameter automat-
ically invalidates the affected stages.

## 4 Feature Extraction

### 4.1 Signal-Derived Features (Acoustic)

For each phoneme token, you must extract the following acoustic descriptors from the
WAV segment delimited by the TextGrid boundaries.

(^3) For the more courageous among you, I also invite you to have a look at the Snakefile, which, to my
great regret, we didn’t have the time to use in class.


```
Table 1: Acoustic descriptors to be extracted per phoneme token.
```
**Descriptor Symbol Extraction method**

Duration d TextGrid boundary difference (ms)
First formant (midpoint) F 1 LPC viaparselmouth.Sound.to_formant_burg()
Second formant (midpoint) F 2 idem
Third formant (midpoint) F 3 idem (vowels only)
Fundamental frequency (mean) f 0 Autocorrelation, voiced segments only
Spectral centre of gravity SCG parselmouth.Sound.to_spectrum()(fricatives)

Use the midpoint of the phoneme interval for all spectral measurements (F1, F2, F3). For
long vowels (duration> 80 ms), additionally extract measurements at 25% and 75% of
the interval and report whether using the trajectory rather than the midpoint changes
your conclusions.

**LPC parameters** : setmax_formantto 5000 Hz for female speakers and 4500 Hz for male
speakers; usen_formants = 5.

Missing values (formant tracker failures, voiced segments wheref 0 is undefined) must be
handled explicitly. Report the proportion of missing values per phoneme class and per
group, and justify your imputation or exclusion strategy.

### 4.2 Neural Representations.

Neural representations are extracted from the intermediate layers of a pre-trained speech
models of your choice.

#### 4.2.1 Whisper

Whisper[8] processes log-mel spectrograms and produces a sequence of hidden states of
dimensiondWhisper= 1024(forwhisper-medium) ordWhisper= 1280(forwhisper-large-
v3).

For each phoneme token, extract the hidden states from a specified encoder layer at the
time steps that overlap with the phoneme interval, then average-pool across time:

```
hWhispertoken =
```
##### 1

##### |T|

##### ∑

```
t∈T
```
```
h(tl), (1)
```
whereT is the set of time steps overlapping with the phoneme interval andh(tl)is the
hidden state at layerland time stept.

You must experiment with at least two encoder layers: one from the lower half of the
network (layers 1–8 forwhisper-medium) and one from the upper half (layers 17–24).

#### 4.2.2 XLS-R.

XLS-R[1] (facebook/wav2vec2-large-xlsr-53) is a self-supervised model trained on
56,000 hours of multilingual speech using a contrastive masked prediction objective. It
produces contextualised representations of dimensiondXLSR= 1024.

Apply the same extraction procedure as forWhisper(Equation1), selecting the hidden
states from a specified transformer layer. Experiment with layers from the lower (layers
1–6), middle (layers 7–12), and upper (layers 13–24) thirds of the network.


## 5 Descriptive Statistics

Before applying any statistical test, you must characterise both families of representations
thoroughly. Good descriptive statistics serve two purposes: they reveal the structure of
the data, and they allow the reader to assess whether subsequent modelling assumptions
are plausible.

### 5.1 Acoustic Features.

For each phoneme of interest (at minimum all French oral vowels) and each speaker group
(L1/F, L1/M, L2/F, L2/M), report:

- mean, median, and standard deviation ofF 1 andF 2 (after Lobanov normalisation);
- interquartile range (IQR) as a measure of spread;
- coefficient of variation (CV=σ/μ) to compare relative variability across phonemes
    on comparable scales.

Decompose the total observed variance inF 1 for each phoneme into:

```
σtotal^2 =σ^2 inter-speaker+σ^2 intra-speaker+σ^2 residual. (2)
```
Produce the following visualisations:

1. **Vowel chart** (F 1 vs.F 2 ,F 1 axis inverted following IPA convention): per-phoneme
    centroids by speaker group with 95% confidence ellipses.
2. **Box plots** ofF 1 andF 2 per phoneme, stratified by L1 status and gender.
3. **Strip/violin plots** of intra-speaker variability across repetitions for a selected sub-
    set.

### 5.2 Neural Representations.

Neural representations live in a high-dimensional space and cannot be visualised directly.
Apply **PCA** and **UMAP** to reduce theWhisperandXLS-Rrepresentations to two dimen-
sions. For each model and each dimensionality reduction method:

1. Plot the 2D projections, colouring points by phoneme label, by L1 status, and by
    gender (three separate plots).
2. Compute the **between-class variance ratio** (ratio of between-phoneme variance
    to total variance in the 2D space) and compare it across the two models and the two
    DR methods.
3. Compute the **average cosine similarity** between pairs of tokens of the same phon-
    eme ( _within-phoneme similarity_ ) and between pairs of different phonemes ( _between-_
    _phoneme similarity_ ), and report the ratio.

### 5.3 Cross-Representation Comparison.

For each phoneme and each speaker, you have (at least) three representations: the acoustic
vector(F 1 , F 2 ), theWhisperembedding, and theXLS-Rembedding. Compute the pairwise
Representational Similarity Matrix (RSM) for each representation type: a matrixS∈
RN×NwhereSijis the cosine similarity (for neural) or negative Euclidean distance (for


acoustic) between tokensiandj. Compare the RSMs across representations using the
Mantel test (rank correlation between the upper triangles of two RSMs).

```
Questions
```
1. Explain what PCA and UMAP can be used for and how the two approaches
    differ.
2. Which phonemes exhibit the greatest inter-speaker variability in the acoustic
    space? Is this reflected in the neural representation space?
3. In the UMAP projection, doWhisperandXLS-Rrepresentations form clearly
    separable phoneme clusters? Are the clusters aligned with the vowel trapezoid
    structure?
4. What is the Mantel correlation between the acoustic RSM and theWhisper
    RSM? Between the acoustic RSM and theXLS-RRSM? What does the relative
    magnitude of these correlations suggest?

## 6 Statistical Tests

This section introduces formal hypothesis testing to evaluate group differences and to
quantify distances between phonemic categories, for both acoustic and neural representa-
tions.

### 6.1 Group Comparisons

**L1 vs. L2 on Acoustic Features** For each vowel phoneme, test whether the mean of
F 1 (andF 2 ) differs between L1 and L2 speakers:

- Check normality (Shapiro–Wilk, Q–Q plots) and homogeneity of variances (Levene’s
    test).
- Apply a two-samplet-test if assumptions hold; otherwise Mann–WhitneyU.
- Apply Benjamini–Hochberg FDR correction across all vowels.

**Gender Differences** The gender factor has a confounding effect on formant frequencies,
since male speakers have longer vocal tracts and hence systematically lower formant val-
ues. Apply Lobanov normalisation _before_ comparing speakers of different genders. After
normalisation, test whether a residual gender effect persists using a paired test at the
speaker level.

**L1 vs. L2 on Neural Representations** For each phoneme, test whether the mean
neural representation differs between L1 and L2 speakers using a permutation test on
cosine distance:

1. Compute the observed mean cosine distance between the L1 centroid and the L
    centroid for phonemep.
2. Under the null hypothesis, group membership is exchangeable. Permute speaker
    labelsB= 5000times and recompute the centroid distance each time to obtain a
    null distribution.
3. Report the permutationp-value and apply BH correction.


### 6.2 Inter-phoneme Distances.

**Acoustic Distance Matrix** Compute a pairwise distance matrixDacbetween phoneme
centroids in the normalised(F 1 , F 2 )space:

- Euclidean:dE(p,q) =‖p−q‖ 2 ;
- Mahalanobis:dM(p,q) =

##### √

```
(p−q)>−^1 (p−q), where is the pooled within-phoneme
covariance.
```
**Neural Distance Matrices** Compute analogous pairwise distance matricesDWhand
DXLin the neural representation spaces, using cosine distance between per-phoneme mean
embeddings.

**Comparing Distance Structures** Compare the three distance matrices using the
Mantel test (rank-order correlation on the upper triangular elements). Report:

- the MantelrbetweenDacandDWh;
- the MantelrbetweenDacandDXL;
- the MantelrbetweenDWhandDXL.

Additionally, for a selected subset of phoneme pairs ( _e.g._ /e/–/E/, /o/–/O/, /y/–/u/),
estimate the 95% bootstrap CI on each distance measure. Resample at the speaker level.

**Phoneme Identification** Build a nearest-centroid classifier for each representation type
separately (acoustic and neural). Evaluate on a leave-one-speaker-out cross-validation
scheme:

- overall accuracy and per-classF 1 score;
- confusion matrix (heatmap).

Compare classification accuracy across representation types and across L1/L2 groups using
a McNemar test on matched pairs.

```
Questions
```
5. After FDR correction, for which vowels does the L1/L2 difference persist in (a)
    acoustic features and (b) neural representations? Do the two lists agree?
6. Which distance structure (Dac,DWh, orDXL) best captures the phonological
    distances expected from the IPA vowel trapezoid?
7. Which representation type yields the highest phoneme identification accuracy?
    Does the advantage of neural representations (if any) differ between L1 and L
    speakers?

## 7 Linear Mixed-Effects Models

Mixed-effects models allow you to account simultaneously for fixed effects of interest and
random variation due to speaker identity, while correctly propagating uncertainty across
levels of the hierarchy.


### 7.1 Model for Acoustic Features.

Letyijkdenote the value ofF 1 (orF 2 ) for thek-th repetition of phonemejproduced by
speakeri. The baseline model is:

```
yijk=β 0 +β 1 ·L2i+β 2 ·Malei+β 3 ·L2i×Malei+ui+εijk, (3)
```
whereui∼N(0, σu^2 )is the random intercept for speakeriandεijk ∼N(0, σ^2 )is the
residual error.

```
Note
The variable Maleicodes for the gender of speakeri(1 if male, 0 if female). This
coding is applied after Lobanov normalisation, so the coefficientβ 2 captures any
residual gender effect not removed by normalisation.
```
### 7.2 Model for Neural Representations.

Neural representations are high-dimensional. To apply mixed-effects modelling, project
them to the firstd = 5principal components (fitted on the training split) and fit a
separate LME for each PC dimension. Alternatively, apply a **distance-based LME** (db-
LME) using thelme4framework with a Euclidean distance matrix as the response — this
approach is more principled but more technically demanding.

### 7.3 Model Building Strategy.

Follow this sequence for both acoustic and neural (PC-projected) responses:

1. **Null model** : intercept + random speaker intercept only (for ICC computation).
2. **Main-effects model** : add L1 status and gender as fixed effects.
3. **Full model** : add the L1×Gender interaction.
4. **Extended model** : add phonological context as a fixed effect (vowel height: high/mid/low).
5. **Random-slope model** : test whether adding a random slope for L1 status by
    speaker improves fit.

Compare nested models using likelihood-ratio tests (ML estimation) and AIC/BIC. Report
the ICC from the null model:

```
ICC=
```
```
σˆ^2 u
σˆu^2 + ˆσ^2
```
##### . (4)

### 7.4 Comparing Representation Types.

After model selection, compare the variance explained (marginal and conditional R^2 )
across the three representation types for the same target response (e.g. the L1/L2 con-
trast). This provides a quantitative answer to the question of which representation is more
sensitive to the L1/L2 distinction.

```
Important
When comparing models that differ in their random-effects structure, use ML (not
REML) for the likelihood-ratio test. Failing to do so invalidates the test statistic.
```

```
Questions
```
8. What is the ICC forF 1 of /a/? Does it differ from the ICC computed on the
    first PC of theWhisperrepresentations for /a/? What does this comparison
    suggest about the speaker-specificity of the two representation types?
9. Is the L1×Gender interaction significant in the acoustic model? Is the same
    interaction significant in theWhispermodel? Discuss any discrepancy.
10. Which representation type yields the highest marginalR^2 for the L1/L2 fixed
effect? How does this compare to the phoneme identification results from Module
2?

## 8 Confidence Intervals and ROPE

A statistically significant result (p < α) does not imply a practically meaningful effect. In
this section, you will have to reason about effect sizes directly, using confidence intervals
and the Region of Practical Equivalence.

### 8.1 CIs on Acoustic Contrasts

From the fixed-effects estimates of your selected acoustic model, compute 95% profile
likelihood confidence intervals for:

- the L1/L2 difference inF 1 for each vowel;
- the L1/L2 difference inF 2 for each vowel;
- the L1×Gender interaction contrast, if retained.

Present these as a forest plot, with phonemes on they-axis and the estimated difference
with its CI on thex-axis.

### 8.2 CIs on Neural Contrasts

For each phoneme, compute the 95% bootstrap CI on the cosine distance between the
L1 and L2 centroids inWhisperandXLS-Rspace (speaker-level resampling,B= 2000).
Present as an analogous forest plot.

### 8.3 Defining the ROPE.

#### 8.3.1 Acoustic ROPE.

Define a ROPE for the L1/L2 contrast inF 1 based on the just-noticeable difference (JND)
for formant frequencies, approximately 3–5% of the formant value (≈ 15 –25 Hz for typ-
icalF 1 values). Use[− 20 ,+20]Hz as the default ROPE (justify with reference to the
psychoacoustic literature).

#### 8.3.2 Neural ROPE.

For the cosine distance between L1 and L2 centroids, define a ROPE around zero:[0, δ 0 ]
whereδ 0 should be justified empirically. A principled choice is to setδ 0 equal to the mean
intra-speaker cosine distance (the average distance between tokens of the same phoneme
produced by the same speaker), as this represents the baseline “noise floor” of the repres-
entation.


### 8.4 ROPE Classification

Classify each contrast as:

- **Equivalent** : the 95% CI falls entirely within the ROPE.
- **Non-equivalent** : the 95% CI falls entirely outside the ROPE.
- **Indeterminate** : the CI overlaps with the ROPE boundary.

Produce a summary table with one row per (phoneme, representation type) pair, showing
the point estimate, the CI, and the ROPE classification.

```
Questions
```
11. Identify at least one phoneme for which the L1/L2 contrast is statistically sig-
    nificant (p < 0. 05 ) but falls within the acoustic ROPE. Is the same contrast
    classified as equivalent in the neural ROPE analysis?
12. For which representation type is a larger proportion of contrasts classified as non-
    equivalent (practically significant)? What does this suggest about the sensitivity
    of each representation to L1 interference?
13. Are there phonemes for which the acoustic and neural ROPE classifications are
    in disagreement? Propose a phonetically motivated explanation.

## 9 Hierarchical Clustering

This section asks you to discover the phonological structure of French using only acoustic
or neural measurements, without any prior phonological labels, and to compare how well
each representation type recovers that structure.

### 9.1 Clustering of French Oral Vowels

For each representation type (acoustic,Whisper,XLS-R, ...), represent each phoneme as
its mean vector across all speakers and repetitions (after normalisation / PCA). Apply
hierarchical agglomerative clustering:

- linkage: Ward’s minimum variance;
- distance: Euclidean (acoustic), cosine (neural).

The expected structure, from the French vowel trapezoid, groups vowels along two dimen-
sions: front/back (anterior /i, e,E, a/ vs. posterior /u, o,O/) and rounded/unrounded
(central /y, ø, œ/).

Evaluate each clustering against the ground-truth front/back and high/mid/low partitions
using the Adjusted Rand Index (ARI). Present results as a table comparing ARI scores
across representation types.

### 9.2 Consonants vs. Vowels

Extend the analysis to include at least six consonants covering different manner and place
classes. For acoustic features, supplement F1/F2 with duration and spectral centre of
gravity (for obstruents). For neural representations, use the same extraction procedure as
for vowels.


Investigate whether clustering recovers the consonant/vowel boundary, and which repres-
entation type is better able to do so. Discuss the behaviour of sonorous consonants (nasals,
laterals, glides) which are acoustically intermediate.

### 9.3 Clustering of Speakers

Represent each speaker as the concatenation of their per-phoneme mean representations
(all vowels). Apply hierarchical clustering on speakers. The research question is whether
the clustering recovers the L1/L2 or gender groupings.

Perform this analysis separately for acoustic,Whisper, and XLS-Rrepresentations and
compare ARI scores against the L1/L2 and gender ground truths.

### 9.4 Determining the Number of Clusters

Justifykusing the silhouette coefficient, dendrogram height, and linguistic coherence. If
the three criteria disagree, discuss which takes priority and why.

```
Questions
```
14. Which representation type yields the highest ARI against the front/back vowel
    distinction? Against the high/mid/low distinction?
15. In the speaker clustering, which factor — L1/L2 status or gender — is more
    strongly recovered, and does this depend on the representation type?
16. Are there any phonemes that are systematically misclassified across all three
    representation types? What does this suggest about the limits of acoustic and
    neural similarity as proxies for phonological category?

## 10 Technical Guidance

### 10.1 Lobanov Normalisation

To compute the Lobanov-normalised formant valueFj∗for formantjand speakers:

```
Fj,s∗ =
Fj,s−F ̄j,s
SD(Fj,s)
```
##### , (5)

whereF ̄j,sand SD(Fj,s)are computed over all vowel tokens produced by speakers. Consult
only vowel tokens for this computation; including consonants will bias the normalisation.

### 10.2 Bootstrap — Level of Resampling.

When computing bootstrap CIs on quantities that involve multiple speakers, resample at
the _speaker level_ : drawlspeakers with replacement and use all tokens from the selec-
ted speakers. Token-level resampling ignores between-speaker dependence and produces
artificially narrow CIs.

### 10.3 Adjusted Rand Index.

##### ARI(U, V) =

##### RI(U, V)−E[RI]

```
max(RI)−E[RI]
```
##### , (6)

where RI is the unadjusted Rand Index. An ARI of 1 indicates perfect agreement; ARI
near 0 is no better than chance; negative values are possible.


## References

```
[1] Babu, A., Wang, C., Tjandra, A., Lakhotia, K., Xu, Q., Goyal, N., Singh, K., von
Platen, P., Saraf, Y., Pino, J., Baevski, A., Conneau, A., and Auli, M. (2022). XLS-R:
Self-supervised cross-lingual speech representation learning at scale. In Proceedings
of Interspeech 2022 , pages 2278–2282.
[2] Baayen, R. H., Davidson, D. J., and Bates, D. M. (2008). Mixed-effects modelling
with crossed random effects for subjects and items. Journal of Memory and Language ,
59(4):390–412.
[3] Bates, D., Mächler, M., Bolker, B., and Walker, S. (2015). Fitting linear mixed-effects
models usinglme4. Journal of Statistical Software , 67(1):1–48.
[4] Johnson, K. (2008). Quantitative Methods in Linguistics. Blackwell, Oxford.
[5] Kruschke, J. K. and Liddell, T. M. (2018). The Bayesian new statistics: Hypothesis
testing, estimation, meta-analysis, and power analysis from a Bayesian perspective.
Psychonomic Bulletin & Review , 25(1):178–206.
[6] Lobanov, B. M. (1971). Classification of Russian vowels spoken by different speakers.
Journal of the Acoustical Society of America , 49(2B):606–608.
[7] McAuliffe, M., Socolof, M., Mihuc, S., Wagner, M., and Sonderegger, M. (2017).
Montreal Forced Aligner: Trainable text-speech alignment using Kaldi. In Proceedings
of Interspeech 2017 , pages 498–502.
[8] Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., and Sutskever, I.
(2023). Robust speech recognition via large-scale weak supervision. In Proceedings of
ICML 2023.
[9] Ward, J. H. (1963). Hierarchical grouping to optimise an objective function. Journal
of the American Statistical Association , 58(301):236–244.
```

