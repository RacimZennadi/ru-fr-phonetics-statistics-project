# Project Report Draft

## 1. Introduction

This project examines whether phonological structure, L1/L2 differences, and speaker variation can be captured equally well by two different kinds of speech representation. The first family consists of signal-derived acoustic features extracted directly from the waveform, such as formant frequencies, duration, pitch, and spectral shape. The second family consists of neural representations derived from intermediate layers of pretrained speech models such as Whisper and XLS-R.

The comparison matters because the two families offer different strengths. Acoustic features are interpretable and closely tied to phonetic theory, but they depend on measurement choices and may miss broader contextual structure. Neural representations are less transparent, but they may encode phonological and speaker-level information in a richer and more distributed way. The aim of the project is to test how these representations differ in their ability to reflect phoneme categories, speaker grouping, and L1 interference in a phonetically aligned corpus of French speech.

More concretely, the project tests whether these representations separate phoneme categories, distinguish L1 and L2 speakers, and capture speaker-level variation.

## 2. Corpus

The data come from the Russian-French Interference Corpus, distributed through ORTOLANG. The corpus contains French sentences produced by both native French speakers and native Russian speakers learning French. It includes aligned audio and annotation files designed for phonetic analysis.

The speaker design follows a 2 x 2 factorial structure defined by L1 status and gender. The two L1 groups are native French speakers and Russian L1 speakers producing French as an L2. The gender factor includes female and male speakers. The corpus subset used here contains 19 speakers, 78 distinct sentence stimuli per speaker, and 22919 phoneme tokens in total. In this corpus subset, each stimulus was recorded once per speaker, so the repetition index is 1 for all files.

The speaker counts by L1 status and gender are shown below.

| L1 status | Female | Male |
| --- | ---: | ---: |
| French | 2 | 7 |
| Russian | 8 | 2 |

Each speaker folder contains one recording set per sentence, with four linked file types: a `.wav` audio file, a `.TextGrid` file with word- and phone-level alignment, a `_words.csv` file with word timings, and a `.txt` transcript file. The TextGrid files provide the phoneme boundaries used throughout the current pipeline.

## 3. Data Pipeline

The project is organised as a staged pipeline. The first stage parses the corpus and converts the aligned annotation files into a single phoneme-level table. The second stage extracts acoustic measurements from the waveform for each phoneme token. The third and fourth stages will extract neural representations from Whisper and XLS-R. The fifth stage normalises acoustic features and reduces the dimensionality of neural embeddings. The final stage will run descriptive statistics, hypothesis tests, mixed-effects models, and clustering analyses.

This ordering follows the logic of the data. Later analyses depend on token boundaries, speaker metadata, and feature tables that are created earlier in the pipeline. Acoustic and neural features cannot be normalised before they are extracted, and statistical analysis cannot be carried out before the representations are prepared in a comparable form.

Dependency tracking is handled with DVC. Each stage declares its inputs, outputs, and parameter dependencies. As a result, changing a parameter in the configuration file automatically invalidates the relevant downstream stages and keeps the workflow reproducible.

## 4. Corpus Parsing (`parse_corpus`)

The parsing stage produced one row per phoneme token. Each row contains the speaker ID, sentence ID, repetition index, phoneme label, onset, offset, duration in milliseconds, L1 status, and gender. The token table is built from the phone tier of each TextGrid file and linked to the metadata table by speaker ID.

The TextGrid files were parsed directly as plain text interval tiers. Silence and empty intervals were excluded because they do not represent phoneme tokens. Word timing files and sentence transcripts were also checked at this stage so that malformed or missing side files could be reported early, even though the phoneme table itself is derived from the phone tier.

The raw annotation inventory contained 89 distinct phoneme labels. After IPA normalisation, this was reduced to 48 labels. The reduction came mainly from the removal of annotation noise such as diacritics, length marks, devoicing markers, and note-like prefixes embedded in a small number of labels. The original annotation was preserved in a `phoneme_raw` column so that every normalised label remains traceable to the source annotation.

One notable outcome of the parsing stage is that the vowel /ɔ/ is absent from the corpus annotations. A direct check of the raw labels showed that no token was annotated as /ɔ/, and the normalisation rules did not collapse /ɔ/ into /o/. Because the category is not present in the data, it was removed from the canonical vowel inventory used in later stages.

## 5. Acoustic Feature Extraction (`extract_acoustics`)

Acoustic feature extraction was performed for all 22919 phoneme tokens. F1 and F2 were measured at the midpoint of every token. F3 was measured at the midpoint for vowels only. Mean f0 was extracted for voiced segments using autocorrelation. Spectral centre of gravity was extracted for fricatives only. For vowels longer than 80 ms, additional formant measurements were taken at 25% and 75% of the interval and stored separately from the midpoint values.

Formants were estimated with Burg LPC through Parselmouth. The number of formants was fixed at five. The maximum formant frequency was set to 5000 Hz for female speakers and 4500 Hz for male speakers, following the project specification. Audio files were processed one recording at a time so that each wav file was loaded once and all tokens from that recording were measured together.

The missingness pattern of the acoustic table is summarised below.

| Feature | NaN count | NaN % | Reason |
| --- | ---: | ---: | --- |
| F1 | 0 | 0.0% | Extracted for all tokens |
| F2 | 0 | 0.0% | Extracted for all tokens |
| F3 | 14621 | 63.8% | Vowels only |
| f0 | 7241 | 31.6% | Voiced segments only |
| SCG | 19856 | 86.6% | Fricatives only |
| F1_25 / F2_25 / F1_75 / F2_75 | 18299 | 79.8% | Long vowels only |

This missingness is structural rather than accidental. Non-vowel tokens do not receive F3, non-fricatives do not receive SCG, and short vowels do not receive trajectory formants. The main extraction table therefore remains complete while optional measurements are left empty where they are not meaningful.

An additional sanity check focused on midpoint F2 values for /i/, since a few tokens showed implausibly low values. At the corpus level, the median F2 for /i/ was 2292 Hz, which is consistent with a healthy extraction. A closer inspection showed that 62 of 1874 /i/ tokens, or 3.3%, had suspicious midpoint F2 values. These cases were traced to local tracker failures at the measurement point, not to a systematic error in time indexing or formant extraction. These tokens are identifiable later through the `formant_qc_fail` flag and were not excluded at the extraction stage.

[FIGURE: vowel chart]

## 6. Acoustic Normalisation (`normalise`)

Raw formant values are not directly comparable across speakers because male and female speakers typically differ in vocal tract length, which shifts formant frequencies even when the phonological target is the same. For this reason, the acoustic data were normalised with Lobanov normalisation before any cross-speaker comparison.

The normalisation was performed speaker by speaker. For each speaker, the mean and standard deviation of F1 and F2 were computed using vowel tokens only and excluding tokens that failed a simple formant quality check. Each token's F1 and F2 values were then transformed by subtracting that speaker's mean and dividing by that speaker's standard deviation. The fitted speaker-level statistics were applied to the full acoustic table, including consonants and QC-flagged rows, so the output remained row-aligned with the original feature table.

Before normalisation, a lightweight QC layer identified tokens with implausible raw formant values. A token was flagged if F1 or F2 was missing, if F2 was less than or equal to F1, or if the token was a front vowel with F2 below 500 Hz. In total, 18 tokens were flagged, representing 0.08% of the dataset. By phoneme, the flagged set consists of 15 tokens of /i/ and 3 tokens of /y/. By group, the counts are 11 for Russian L2 female speakers, 3 for native French male speakers, 3 for Russian L2 male speakers, and 1 for native French female speakers.

These flagged tokens were not removed. They remain in the normalised table with a `formant_qc_fail` column so that any later exclusion decision can be reported and justified explicitly at the analysis stage rather than being hidden inside preprocessing.
