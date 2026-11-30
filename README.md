# Do Multilingual Transformers Beat Translation? Sentiment Analysis on Hindi and English Code Mixed Sports Discourse

Code, predictions and result tables for the ICON paper. The release contains no tweet text, usernames or translations. Tweets are identified by ID only.

## Abstract

Hindi and English (Hi-En) code mixing is common on Indian social media, yet sentiment tools for it are seldom validated against human labels with uncertainty estimates. We compare multilingual transformers XLM-RoBERTa and mBERT, with LLM translation followed by the lexicon tool VADER. Our dataset comprises 27,308 tweets about six Indian athletes, with a gold standard of 498 tweets annotated by three bilingual annotators (Fleiss' κ = 0.615). We cross three classifiers with raw, cleaned (URLs, mentions and hashtag symbols removed) and translated text from three sources (a hybrid LLM and Google Translate pipeline, Claude 3.5 Sonnet, GPT-4o-mini). Translation raises VADER's accuracy by 5.4 to 5.8 points, mainly because VADER cannot read Devanagari. For XLM-RoBERTa, cleaning alone gains 5.8 points (p < 0.001), and translation adds only 0.6 to 2.4 further points, none significant. On identical translated text, XLM-RoBERTa is 4.8 to 7.0 points more accurate than VADER, significant after multiple comparison correction only for GPT translations. mBERT has the lowest macro F1 in most conditions because it almost never predicts neutral.

## Key Findings

1. **Translation helps VADER mainly because VADER cannot read Devanagari.** It raises VADER's accuracy by 5.4 to 5.8 points on all gold tweets (Holm p < 0.001).
2. **The gain comes from the tweets that need translating.** Translating only the 84 gold tweets that the language ID rule marks Hindi or code mixed gives VADER +4.6 to +5.2 accuracy, close to translating everything. For XLM-RoBERTa the same control gives +0.0 to +0.4 (Holm p = 1.0).
3. **For XLM-RoBERTa, cleaning does most of the work.** Removing URLs, mentions and `#` symbols gains 5.8 points (p < 0.001), and per class F1 rises from 0.692 / 0.349 / 0.542 to 0.728 / 0.393 / 0.599. Translation then adds only 0.6 to 2.4 points, and none is significant after Holm correction (p = 0.22 to 0.63).
4. **XLM-RoBERTa beats VADER on identical text.** On the same translated tweets it is 4.8 to 7.0 points more accurate, significant after correction only for GPT translations.
5. **Neutral is the hardest class.** Neutral F1 is 0.349 to 0.429 for XLM-RoBERTa and 0.047 to 0.151 for mBERT. mBERT has high accuracy but low macro-F1 because it almost never predicts neutral (4.0 to 6.6% of predictions).
6. **Complementary failure modes.** On raw tweets XLM-RoBERTa recovers 82% of neutral gold tweets but labels 35% of negative and 45% of positive tweets neutral (22% and 32% after cleaning and GPT translation). On cleaned tweets mBERT recovers 82% of negative but only 12% of neutral gold tweets (7 of 60).
7. **Systems agree with the gold labels less than humans agree with each other.** Cohen's κ against the gold labels ranges from 0.277 to 0.441 across the 15 systems, against 0.585 to 0.678 between human annotator pairs.


## Dataset

- 27,308 tweets directed at six Indian athletes across three sports (cricket, boxing, wrestling).
- A 498 tweet gold standard with three bilingual annotators (Fleiss' κ = 0.615, Krippendorff's α = 0.616). Label distribution: 48.4% negative, 39.6% positive, 12.0% neutral.

## Data Release

Dataset can be found at: https://drive.google.com/drive/folders/1F2beSzQsGVwkIWFYFMDEnWpMvWn1xxtg?usp=sharing

| File | Content |
| :--- | :--- |
| `all_tweets_combined.csv` | list of all tweets with tweet_id, athlete, raw_content |
| `tweets_gold_standard.csv` | list of 498 tweets selected for human annotation |
| `annotated_tweets_1.csv` | sentiments by annotator 1 |
| `annotated_tweets_2.csv` | sentiments by annotator 2 |
| `annotated_tweets_3.csv` | sentiments by annotator 3 |

