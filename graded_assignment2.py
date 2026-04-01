# """
# Empathy Modeling Pipeline — Interpretations on Reddit Support Posts
#
# Task    : Binary classification — does a response contain an "interpretation"
#           (empathic understanding of the seeker's feelings)?
# Labels  : 0 → no empathy  |  1 or 2 → empathy  (mapped to binary 0/1)
#
# ## Pipeline sections
#
# 0. Global configuration, text cleaning and tokenisation utilities
# 1. Load training set  (binary label mapping, cleaning, tokenisation)
#    1b. Load manually annotated test set  (same processing, labels already 0/1)
# 2. Exploratory Data Analysis (EDA) + visualisations
#    – label distributions, text length histograms, top N-grams, vocabulary overlap
# 3. Linguistic feature definitions + extraction + statistical significance
#    Features: active_listening, emotion_words, validation_phrases,
#              imperative_advice, self_disclosure, question_probing,
#              first_person_i, second_person_you, hedging,
#              vocab_overlap_jaccard, pmi_mean, resp_len_tokens
#    Significance: χ² (binary features), point-biserial r (continuous features)
#    → Only features with p < 0.05 are passed to LR + Linguistic
# 4. BoW / TF-IDF vectoriser pipelines (text → LogisticRegression)
# 5. BERT [CLS] embedding extraction  (pre-trained, no fine-tuning)
# 6. Logistic Regression experiments — 5-fold CV on training set,
#    final evaluation on held-out test set:
#    A. LR + statistically significant linguistic features
#    B. LR + TF-IDF
#    C. LR + BoW
#    D. LR + BERT embeddings
# 7. BERT fine-tuned classifier  (HuggingFace Trainer, weighted loss)
# 8. Predict unlabelled data with the fine-tuned BERT model
# 9. Results visualisation + export (plots, CSVs)
# """

# ── stdlib ────────────────────────────────────────────────────────────────────
import re
import warnings
import os
from collections import Counter
from itertools import chain

# ── data / math ───────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import chi2_contingency, pointbiserialr

# ── NLP ───────────────────────────────────────────────────────────────────────
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

# ── ML ────────────────────────────────────────────────────────────────────────
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    f1_score,
    accuracy_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ── visualisation ─────────────────────────────────────────────────────────────
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

# ── transformers ──────────────────────────────────────────────────────────────
try:
    import torch
    from transformers import (
        BertTokenizer,
        BertModel,
        BertForSequenceClassification,
        Trainer,
        TrainingArguments,
        EarlyStoppingCallback,
    )
    from datasets import Dataset

    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("transformers / torch not installed. BERT will be skipped.")

warnings.filterwarnings("ignore")
nltk.download("punkt",     quiet=True)
nltk.download("stopwords", quiet=True)
nltk.download("punkt_tab", quiet=True)

SEED = 42
np.random.seed(SEED)

###############################################################################
# 0.  GLOBAL VARS FOR GRAPHS + TEXT CLEANING / TOKENISATION
###############################################################################

PALETTE     = {0: "#E05C5C", 1: "#4A9EBF"}
LABEL_NAMES = {0: "No Empathy", 1: "Empathy"}


def clean_text(text: str) -> str:
    """Lowercase, remove URLs, collapse multiple whitespace."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def tokenize_text(text: str, remove_stopwords: bool = False) -> list[str]:
    """Tokenize pre-cleaned text into words, optionally removing stopwords."""
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t.isalpha()]
    if remove_stopwords:
        sw     = set(stopwords.words("english"))
        tokens = [t for t in tokens if t not in sw]
    return tokens


###################################################################################
# 1.  LOAD TRAINING SET
##################################################################################

def load_data(path: str) -> pd.DataFrame:
    """Load training set: binary label mapping, text cleaning, tokenisation."""
    df = pd.read_csv(path)
    df["label"]          = df["level"].apply(lambda x: 0 if x == 0 else 1)
    df["seeker_clean"]   = df["seeker_post"].apply(clean_text)
    df["response_clean"] = df["response_post"].apply(clean_text)
    df["combined_clean"] = df["seeker_clean"] + " [SEP] " + df["response_clean"]

    df["resp_tokens"]    = df["response_clean"].apply(tokenize_text)
    df["resp_tokens_sw"] = df["response_clean"].apply(
        lambda t: tokenize_text(t, remove_stopwords=True))
    df["seek_tokens"]    = df["seeker_clean"].apply(tokenize_text)
    df["seek_tokens_sw"] = df["seeker_clean"].apply(
        lambda t: tokenize_text(t, remove_stopwords=True))

    print(f"Training set: {len(df):,} samples")
    print(f"Label distribution:\n{df['label'].value_counts().to_string()}\n")
    return df


###############################################################################
# 1b. LOAD TEST SET
###############################################################################

def load_test_data(path: str) -> pd.DataFrame:
    """Load manually annotated test set. Same processing as training set but no binary mapping (already 0/1)."""
    df = pd.read_csv(path)
    df["label"]          = df["label"].astype(int)
    df["seeker_clean"]   = df["seeker_post"].apply(clean_text)
    df["response_clean"] = df["response_post"].apply(clean_text)
    df["combined_clean"] = df["seeker_clean"] + " [SEP] " + df["response_clean"]

    df["resp_tokens"]    = df["response_clean"].apply(tokenize_text)
    df["resp_tokens_sw"] = df["response_clean"].apply(
        lambda t: tokenize_text(t, remove_stopwords=True))
    df["seek_tokens"]    = df["seeker_clean"].apply(tokenize_text)
    df["seek_tokens_sw"] = df["seeker_clean"].apply(
        lambda t: tokenize_text(t, remove_stopwords=True))

    print(f"Test set: {len(df):,} samples")
    print(f"Label distribution:\n{df['label'].value_counts().to_string()}\n")
    return df


#############################################################################
# 2.  DATA EXPLORATION + VISUALISATION
#############################################################################

def eda(df: pd.DataFrame, out_dir: str = ".", dataset_name: str = "Training Set") -> None:
    df  = df.copy()
    os.makedirs(out_dir, exist_ok=True)
    tag = dataset_name.lower().replace(" ", "_")

    # 2.1 Label distribution 
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    counts = df["label"].value_counts().sort_index()
    bars   = axes[0].bar(
        [LABEL_NAMES[i] for i in counts.index],
        counts.values,
        color=[PALETTE[i] for i in counts.index],
        edgecolor="white", linewidth=1.5,
    )
    axes[0].bar_label(
        bars,
        labels=[f"{v:,}\n({v/len(df):.1%})" for v in counts.values],
        padding=4, fontsize=10,
    )
    axes[0].set_title(f"Label Distribution (binary): {dataset_name}", fontweight="bold")
    axes[0].set_ylabel("Count")
    axes[0].set_ylim(0, counts.max() * 1.2)

    if "level" in df.columns:
        orig_counts = df["level"].value_counts().sort_index()
        axes[1].bar(
            [f"Level {i}" for i in orig_counts.index],
            orig_counts.values,
            color=["#E05C5C", "#F5A623", "#4A9EBF"],
            edgecolor="white", linewidth=1.5,
        )
        axes[1].set_title(f"Original 3-Level Distribution: {dataset_name}", fontweight="bold")
        axes[1].set_ylabel("Count")
    else:
        axes[1].axis("off")

    fig.suptitle(f"Label Distributions: {dataset_name}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/01_label_distribution_{tag}.png", dpi=150, bbox_inches="tight")
    plt.show(); plt.close()

    # 2.2 Text length distributions 
    df["resp_len"]  = df["resp_tokens"].apply(len)
    df["seek_len"]  = df["seek_tokens"].apply(len)
    df["resp_char"] = df["response_clean"].apply(len)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col, title in zip(
        axes,
        ["seek_len", "resp_len", "resp_char"],
        ["Seeker post (tokens)", "Response (tokens)", "Response (chars)"],
    ):
        for lbl, color in PALETTE.items():
            subset = df[df["label"] == lbl][col]
            if len(subset) == 0:
                continue
            ax.hist(subset, bins=40, alpha=0.65, color=color,
                    label=LABEL_NAMES[lbl], edgecolor="none")
            ax.axvline(subset.median(), color=color, linestyle="--", linewidth=1.5)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Length")
        ax.set_ylabel("Count")
        ax.legend(fontsize=8)
    fig.suptitle(f"Text Length Distributions by Label: {dataset_name}",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/02_text_lengths_{tag}.png", dpi=150, bbox_inches="tight")
    plt.show(); plt.close()

    # ── 2.3 Response length stats + Mann-Whitney ──────────────────────────────
    stats_tbl = df.groupby("label")["resp_len"].describe().round(1)
    stats_tbl.index = [LABEL_NAMES[i] for i in stats_tbl.index]
    print(f"\nResponse token length statistics per label ({dataset_name}):")
    print(stats_tbl.to_string(), "\n")

    grp0 = df[df["label"] == 0]["resp_len"]
    grp1 = df[df["label"] == 1]["resp_len"]
    if len(grp0) > 0 and len(grp1) > 0:
        u, p = stats.mannwhitneyu(grp0, grp1, alternative="two-sided")
        print(f"Mann-Whitney U (response length - label): U={u:.1f}, p={p:.4f}")

    # 2.4 Top N-grams per class 
    def top_ngrams(texts, n=2, top_k=15):
        vec   = CountVectorizer(ngram_range=(n, n), stop_words="english", max_features=5000)
        X     = vec.fit_transform(texts)
        freqs = X.sum(axis=0).A1
        idx   = np.argsort(freqs)[::-1][:top_k]
        terms = np.array(vec.get_feature_names_out())[idx]
        return list(zip(terms, freqs[idx]))

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for row, n in enumerate([1, 2]):
        for col, lbl in enumerate([0, 1]):
            texts = df[df["label"] == lbl]["response_clean"].tolist()
            if len(texts) < 2:
                axes[row][col].axis("off")
                continue
            ngrams      = top_ngrams(texts, n=n, top_k=15)
            terms, freqs = zip(*ngrams)
            ax = axes[row][col]
            ax.barh(terms[::-1], freqs[::-1], color=PALETTE[lbl], alpha=0.85)
            ax.set_title(f"Top {n}-grams — {LABEL_NAMES[lbl]} — {dataset_name}",
                         fontweight="bold")
            ax.set_xlabel("Frequency")
    fig.suptitle(f"Most Frequent N-grams in Responses: {dataset_name}",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/03_top_ngrams_{tag}.png", dpi=150, bbox_inches="tight")
    plt.show(); plt.close()

    # ── 2.5 Vocabulary overlap ────────────────────────────────────────────────
    def overlap_ratio(row):
        s = set(row["seek_tokens_sw"])
        r = set(row["resp_tokens_sw"])  
        if not s or not r:
            return 0.0
        return len(s & r) / len(s | r)

    df["vocab_overlap"] = df.apply(overlap_ratio, axis=1)

    fig, ax = plt.subplots(figsize=(7, 4))
    for lbl, color in PALETTE.items():
        subset = df[df["label"] == lbl]["vocab_overlap"]
        if len(subset) == 0:
            continue
        ax.hist(subset, bins=30, alpha=0.65, color=color,
                label=f"{LABEL_NAMES[lbl]} (med={subset.median():.3f})",
                edgecolor="none")
    ax.set_title(f"Seeker-Response Vocabulary Overlap (Jaccard): {dataset_name}",
                 fontweight="bold")
    ax.set_xlabel("Jaccard overlap")
    ax.set_ylabel("Count")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{out_dir}/05_vocab_overlap_{tag}.png", dpi=150, bbox_inches="tight")
    plt.show(); plt.close()

    grp0 = df[df["label"] == 0]["vocab_overlap"]
    grp1 = df[df["label"] == 1]["vocab_overlap"]
    if len(grp0) > 0 and len(grp1) > 0:
        u, p = stats.mannwhitneyu(grp0, grp1, alternative="two-sided")
        print(f"Vocab overlap Mann-Whitney U: U={u:.1f}, p={p:.4f}\n")


###############################################################################
# 3.  LINGUISTIC FEATURE EXTRACTION + STATISTICAL SIGNIFICANCE
#
# Each pattern is compiled once at module level and reused across all rows.
# FEATURE_PATTERNS maps a short name → compiled regex; the extraction
# function iterates over this dict so adding/removing a feature only
# requires editing one place.
##############################################################################

# Phrases that signal the responder is actively mirroring the seeker's state.
ACTIVE_LISTENING = re.compile(
    r"\b(sounds like|i understand|i hear you|i hear that|seems like|looks like"
    r"|i imagine|i can see|i can tell|i get it|i get that|that makes sense"
    r"|makes total sense|i know how|i know what it|i relate|i can relate)\b"
)

# Emotion-laden vocabulary — a proxy for emotional acknowledgement depth.
EMOTION_WORDS = re.compile(
    r"\b(feel|feels|feeling|felt|sense|emotion|emotional|experience|experienced"
    r"|hurt|pain|suffer|suffering|afraid|scared|terrified|anxious|anxiety"
    r"|lonely|alone|sad|sadness|angry|anger|frustrated|frustration|hopeless"
    r"|overwhelmed|exhausted|numb|empty|lost|broken|devastated|grief|grieve"
    r"|shame|guilt|worry|worried|fear|depressed|depression)\b"
)

# Explicit validation: recognising legitimacy of the seeker's feelings.
VALIDATION_PHRASES = re.compile(
    r"\b(that('s| is) (hard|tough|difficult|a lot|understandable|valid|real"
    r"|exhausting|painful)|that must (be|feel)|it('s| is) (okay|ok|normal|natural"
    r"|understandable)|you('re| are) not alone|not alone|you matter"
    r"|i('m| am) sorry (you|to)|so sorry|i('m| am) here|here for you"
    r"|i believe you|you are heard|i hear you)\b"
)


IMPERATIVE_ADVICE = re.compile(
    r"\b(you should|you need to|try to|you could|consider|make sure|don't forget"
    r"|remember to|just|have you tried|you might want)\b"
)

# Responder shares their own comparable experience to build rapport.
SELF_DISCLOSURE = re.compile(
    r"\b(i (also|too|have|had|went through|experienced|know|went|feel|felt"
    r"|struggle|struggled|deal|dealt|suffer|suffered)|same (here|thing happened"
    r"|for me|with me)|me too|been there|i've been)\b"
)

# Open questions that invite the seeker to elaborate.
QUESTION_PROBING = re.compile(
    r"\b(what (do you|does it|happened|made|are you)|how (do you|are you|does"
    r"|did)|can you tell me|want to talk about|do you want to)\b"
)

# Dict used by extract_linguistic_features() to iterate over all patterns.
FEATURE_PATTERNS: dict[str, re.Pattern] = {
    "active_listening":   ACTIVE_LISTENING,
    "emotion_words":      EMOTION_WORDS,
    "validation_phrases": VALIDATION_PHRASES,
    "imperative_advice":  IMPERATIVE_ADVICE,
    "self_disclosure":    SELF_DISCLOSURE,
    "question_probing":   QUESTION_PROBING,
}


def compute_pmi(df: pd.DataFrame, top_k: int = 500) -> pd.Series:
    """
    Compute per-row mean Pointwise Mutual Information (PMI) between the
    seeker's vocabulary and the response vocabulary.

    PMI(w) = log2( P(w in seeker ∩ w in response) / (P(w in seeker) * P(w in response)) )

    Only the top-k most frequent words in each side are considered to keep
    computation tractable and to filter out rare/noisy tokens.
    Stop-words are already removed in the *_sw token columns.

    Returns a Series of per-row mean PMI values (0.0 when no shared vocab).
    """
    N           = len(df)
    seek_counts = Counter(chain.from_iterable(df["seek_tokens_sw"]))
    resp_counts = Counter(chain.from_iterable(df["resp_tokens_sw"]))
    top_seek    = {w for w, _ in seek_counts.most_common(top_k)}
    top_resp    = {w for w, _ in resp_counts.most_common(top_k)}

    # Precompute co-occurrence counts 
    cooc: Counter = Counter()
    for _, row in df.iterrows():
        s = set(row["seek_tokens_sw"]) & top_seek
        r = set(row["resp_tokens_sw"]) & top_resp
        for w in s & r:
            cooc[w] += 1

    def row_pmi(row) -> float:
        s      = set(row["seek_tokens_sw"]) & top_seek
        r      = set(row["resp_tokens_sw"]) & top_resp
        shared = s & r
        if not shared:
            return 0.0
        pmis = []
        for w in shared:
            p_seek  = seek_counts[w] / N
            p_resp  = resp_counts[w] / N
            p_joint = cooc[w] / N
            if p_joint > 0 and p_seek > 0 and p_resp > 0:
                pmis.append(np.log2(p_joint / (p_seek * p_resp)))
        return float(np.mean(pmis)) if pmis else 0.0

    return df.apply(row_pmi, axis=1)


def extract_linguistic_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build the linguistic feature matrix for one split (train or test).

    For every pattern in FEATURE_PATTERNS two columns are produced:
      <name>_count  — raw match count in the response text
      <name>_bin    — 1 if at least one match, else 0 (for χ² significance)

    Additional hand-crafted features:
      resp_len_tokens       — response length in word tokens
      first_person_i        — count of I/me/my/myself (self-reference)
      second_person_you     — count of you/your/yourself (seeker-reference)
      hedging               — count of epistemic hedges (maybe, perhaps, …)
      vocab_overlap_jaccard — Jaccard similarity of seeker & response token sets
      pmi_mean              — mean PMI of shared seeker–response vocabulary

    Returns a DataFrame with one row per sample, aligned with df.index.
    """
    feats = pd.DataFrame(index=df.index)

    # ── Pattern-based features (count + binary) ───────────────────────────────
    for name, pattern in FEATURE_PATTERNS.items():
        feats[f"{name}_count"] = df["response_clean"].apply(
            lambda t: len(pattern.findall(t)))
        feats[f"{name}_bin"] = (feats[f"{name}_count"] > 0).astype(int)

    # ── Response length (tokens only) ─────────────────────────────────────────
    feats["resp_len_tokens"] = df["resp_tokens"].apply(len)

    # ── Pronoun usage ─────────────────────────────────────────────────────────
    feats["first_person_i"] = df["response_clean"].apply(
        lambda t: len(re.findall(r"\bi\b|\bme\b|\bmy\b|\bmyself\b", t)))
    # Second-person "you" usage reflects direct address of the seeker.
    feats["second_person_you"] = df["response_clean"].apply(
        lambda t: len(re.findall(r"\byou\b|\byour\b|\byourself\b", t)))

    # ── Hedging ───────────────────────────────────────────────────────────────
    # Epistemic hedges
    feats["hedging"] = df["response_clean"].apply(
        lambda t: len(re.findall(
            r"\b(maybe|perhaps|might|could|possibly|seems|seems like|i think"
            r"|i believe|not sure|i guess|probably)\b", t)))

    # ── Seeker–response vocabulary overlap (Jaccard) ──────────────────────────
    # Measures how much the response mirrors the seeker's own vocabulary
    # (stop-words removed before computing overlap).
    def jaccard(row):
        s = set(row["seek_tokens_sw"])
        r = set(row["resp_tokens_sw"])
        if not s or not r:
            return 0.0
        return len(s & r) / len(s | r)

    feats["vocab_overlap_jaccard"] = df.apply(jaccard, axis=1)

    # ── PMI (pointwise mutual information) ───────────────────────────────────
    # Mean PMI of vocabulary shared between seeker and response;
    print("Computing PMI…")
    feats["pmi_mean"] = compute_pmi(df)

    return feats


def statistical_significance(
    feats: pd.DataFrame,
    labels: pd.Series,
    out_dir: str = ".",
) -> pd.DataFrame:
    """
    Test every feature for association with the binary label.

    Binary features  → Pearson χ² (2×2 contingency table).
    Continuous features → point-biserial correlation with the label.

    Returns a DataFrame sorted by ascending p-value with columns:
      feature, test, statistic, p_value, significant_005, significant_001

    The caller uses the returned DataFrame to select only significant
    features (p < 0.05) for model training.
    """
    results = []
    for col in feats.columns:
        x = feats[col].values
        y = labels.values

        is_binary = (pd.Series(x).isin([0, 1]).all()) and (len(np.unique(x)) == 2)

        if is_binary:
            ct = pd.crosstab(x, y)
            if ct.shape == (2, 2):
                chi2, p, _, _ = chi2_contingency(ct)
                results.append({"feature": col, "test": "chi2",
                                 "statistic": chi2, "p_value": p})
            else:
                results.append({"feature": col, "test": "chi2",
                                 "statistic": np.nan, "p_value": np.nan})
        else:
            r, p = pointbiserialr(y, x)
            results.append({"feature": col, "test": "pointbiserial",
                             "statistic": r, "p_value": p})

    sig_df = (
        pd.DataFrame(results)
        .dropna(subset=["p_value"])
        .sort_values("p_value")
        .reset_index(drop=True)
    )
    sig_df["significant_005"] = sig_df["p_value"] < 0.05
    sig_df["significant_001"] = sig_df["p_value"] < 0.01

    top = sig_df.head(25).copy()
    top["-log10(p)"] = -np.log10(top["p_value"].clip(lower=1e-300))

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = ["#E05C5C" if p < 0.05 else "#AAAAAA" for p in top["p_value"]]
    ax.barh(top["feature"][::-1], top["-log10(p)"][::-1],
            color=colors[::-1], edgecolor="none")
    ax.axvline(-np.log10(0.05), color="black", linestyle="--",
               linewidth=1.2, label="p = 0.05")
    ax.axvline(-np.log10(0.01), color="grey",  linestyle=":",
               linewidth=1.2, label="p = 0.01")
    ax.set_xlabel("-log₁₀(p-value)")
    ax.set_title("Feature Statistical Significance (red = p < 0.05)", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{out_dir}/06_feature_significance.png", dpi=150, bbox_inches="tight")
    plt.show(); plt.close()

    print("\nTop 20 most significant features:")
    print(sig_df.head(20).to_string(index=False))
    return sig_df


def plot_feature_means(
    feats: pd.DataFrame,
    labels: pd.Series,
    out_dir: str = ".",
) -> None:
    cont_cols = [c for c in feats.columns
                 if feats[c].nunique() > 2 and feats[c].dtype != object]
    subset         = feats[cont_cols].copy()
    subset["label"] = labels.values
    mean_df        = subset.groupby("label")[cont_cols].mean().T
    mean_df.columns = [LABEL_NAMES[c] for c in mean_df.columns]

    #min-max normalisation across both class means (visual comparison)
    row_min  = mean_df.min(axis=1)
    row_max  = mean_df.max(axis=1)
    normed   = mean_df.sub(row_min, axis=0).div((row_max - row_min).replace(0, 1e-9), axis=0)

    top_feats = normed.abs().max(axis=1).nlargest(15).index
    normed    = normed.loc[top_feats]

    ax = normed.plot(kind="barh", figsize=(10, 7),
                     color=[PALETTE[0], PALETTE[1]], alpha=0.85, edgecolor="none")
    ax.set_title("Normalised Mean Feature Values per Class (top 15)", fontweight="bold")
    ax.set_xlabel("Min-max normalised mean value")
    ax.legend(title="Label")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/07_feature_means.png", dpi=150, bbox_inches="tight")
    plt.show(); plt.close()


###############################################################################
# 4.  BOW / TF-IDF VECTORIZERS + LOGISTIC REGRESSION PIPELINES
###############################################################################

def make_bow_pipeline(mode: str = "tfidf", max_features: int = 5000) -> Pipeline:
    """
    Build a sklearn Pipeline: text vectoriser → Logistic Regression.

    mode="tfidf" : TF-IDF with sublinear TF scaling and unigrams + bigrams.
    mode="count" : Raw count BoW with unigrams + bigrams.

    The vectoriser is fitted inside each CV fold by cross_validate, so there
    is no leakage of vocabulary statistics from held-out folds.
    """
    if mode == "tfidf":
        vec = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True, 
        )
    else: 
        vec = CountVectorizer(
            max_features=max_features,
            ngram_range=(1, 2),
            stop_words="english",  
        )
    clf = LogisticRegression(max_iter=1000, random_state=SEED,
                             C=1.0, class_weight="balanced")
    return Pipeline([("vec", vec), ("clf", clf)])


def make_dense_pipeline() -> Pipeline:
    """
    Build a sklearn Pipeline: StandardScaler → Logistic Regression.

    Used for dense numeric inputs (linguistic features, BERT embeddings).
    StandardScaler is re-fitted inside each CV fold by cross_validate.
    """
    clf = LogisticRegression(max_iter=1000, random_state=SEED,
                             C=1.0, class_weight="balanced")
    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])


##############################################################################
# 5.  BERT EMBEDDDINGS
##################################################################################

def get_bert_embeddings(
    texts_a: list[str],
    texts_b: list[str],
    model_name: str = "bert-base-uncased",
    batch_size: int = 32,
    max_length: int = 512,
    device: str = "cpu",
) -> np.ndarray:
    """
    Extract [CLS] token embeddings from pre-trained BERT (no fine-tuning).

    The seeker post (texts_a) and response post (texts_b) are passed as a
    sentence-pair, so BERT's segment embeddings distinguish the two sides.
    The [CLS] representation of the final layer is used as a fixed-size
    summary vector for the whole pair.

    Returns an array of shape (N, 768).
    """
    if not TRANSFORMERS_AVAILABLE:
        raise RuntimeError("transformers not installed.")

    tokenizer = BertTokenizer.from_pretrained(model_name)
    model     = BertModel.from_pretrained(model_name).to(device)
    model.eval()

    embeddings = []
    for i in range(0, len(texts_a), batch_size):
        batch_a = texts_a[i : i + batch_size]
        batch_b = texts_b[i : i + batch_size]
        enc = tokenizer(
            batch_a,
            batch_b,               
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            out = model(**enc)
        cls = out.last_hidden_state[:, 0, :].cpu().numpy()
        embeddings.append(cls)
        if i % (batch_size * 10) == 0:
            print(f"  Embedded {i + len(batch_a)}/{len(texts_a)}")

    return np.vstack(embeddings)


################################################################################
# 6.  LOGISTIC REGRESSION: cross validation training + test-set evaluation
################################################################################

def train_and_evaluate_lr(
    train_input,
    y_train: np.ndarray,
    test_input,
    y_test: np.ndarray,
    name: str,
    pipeline: Pipeline,
    cv: int = 5,
    seed: int = SEED,
) -> dict:
    """
    Run a two-phase evaluation for one Logistic Regression variant:

    Phase 1 — Cross-validation on the training set (stratified k-fold).
              Reports mean ± std for Accuracy, F1, and F1-Macro.

    Phase 2 — Fit on the full training set, evaluate on the held-out test set.
              Reports per-class precision/recall/F1 and overall metrics.

    train_input / test_input can be either:
      • a list of strings  (for BoW / TF-IDF pipelines)
      • a 2-D numpy array  (for linguistic features or BERT embeddings)

    Returns a dict with all CV and test-set metrics for results aggregation.
    """
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed)

    cv_results = cross_validate(
        pipeline, train_input, y_train,
        cv=skf,
        scoring={"accuracy": "accuracy", "f1": "f1", "f1_macro": "f1_macro"},
        return_train_score=False,
    )
    accs = cv_results["test_accuracy"]
    f1s  = cv_results["test_f1"]
    f1m  = cv_results["test_f1_macro"]

    print(f"\n[LR | {name}] CV on training set ({cv} folds):")
    print(f"  Acc={accs.mean():.3f}±{accs.std():.3f}  "
          f"F1={f1s.mean():.3f}±{f1s.std():.3f}  "
          f"F1-macro={f1m.mean():.3f}±{f1m.std():.3f}")

    pipeline.fit(train_input, y_train)
    y_pred  = pipeline.predict(test_input)

    test_acc   = accuracy_score(y_test, y_pred)
    test_f1    = f1_score(y_test, y_pred)
    test_f1mac = f1_score(y_test, y_pred, average="macro")

    print(f"\n[LR | {name}] Evaluation on test set:")
    print(f"  Acc={test_acc:.3f}  F1={test_f1:.3f}  "
          f"F1-macro={test_f1mac:.3f}")
    print(f"\n  Per-class report:\n"
          f"{classification_report(y_test, y_pred, target_names=['No Empathy','Empathy'])}")

    return {
        "method":        name,
        "cv_acc_mean":   accs.mean(), "cv_acc_std":   accs.std(),
        "cv_f1_mean":    f1s.mean(),  "cv_f1_std":    f1s.std(),
        "cv_f1mac_mean": f1m.mean(),  "cv_f1mac_std": f1m.std(),
        "test_acc":      test_acc,
        "test_f1":       test_f1,
        "test_f1_macro": test_f1mac,
    }


# #############################################################################
# 7.  BERT FINE-TUNED CLASSIFIER
#################################################################################

def finetune_bert(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    label_col: str = "label",
    model_name: str = "bert-base-uncased",
    output_dir: str = "./bert_empathy",
    epochs: int = 3,
    batch_size: int = 16,
    max_length: int = 512,          
) -> dict:
    """
    Fine-tune BERT on the full training set, evaluate on the test set.
    """
    if not TRANSFORMERS_AVAILABLE:
        print("Skipping fine-tuned BERT bc transformers not installed.")
        return {}, None, None

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nFine-tuning BERT on {device} …")

    tokenizer = BertTokenizer.from_pretrained(model_name)

    def tokenize_fn(examples):
        return tokenizer(
            examples["seeker_clean"],
            examples["response_clean"],
            padding="max_length",
            truncation=True,
            max_length=max_length,
        )

    cols_needed = ["seeker_clean", "response_clean", label_col]
    train_hf    = Dataset.from_pandas(df_train[cols_needed].reset_index(drop=True))
    test_hf     = Dataset.from_pandas(df_test[cols_needed].reset_index(drop=True))

    train_hf = train_hf.map(tokenize_fn, batched=True)
    test_hf  = test_hf.map(tokenize_fn,  batched=True)

    train_hf = train_hf.rename_column(label_col, "labels")
    test_hf  = test_hf.rename_column(label_col,  "labels")

    for ds in [train_hf, test_hf]:
        ds.set_format(
            "torch",
            columns=["input_ids", "attention_mask", "token_type_ids", "labels"],
        )

    # Class weights (class_weight='balanced' used in LR baselines)
    counts    = df_train[label_col].value_counts().sort_index()
    total     = counts.sum()
    n_classes = len(counts)
    weights   = torch.tensor(
        [total / (n_classes * counts[i]) for i in range(n_classes)],
        dtype=torch.float,
    ).to(device)


    model = BertForSequenceClassification.from_pretrained(model_name, num_labels=2)

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels  = inputs.pop("labels")
            outputs = model(**inputs)
            logits  = outputs.logits
            loss    = torch.nn.CrossEntropyLoss(weight=weights)(logits, labels)
            return (loss, outputs) if return_outputs else loss

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = logits.argmax(axis=-1)
        return {
            "accuracy": accuracy_score(labels, preds),
            "f1":       f1_score(labels, preds),
            "f1_macro": f1_score(labels, preds, average="macro"),
        }

    args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        eval_strategy="epoch",          
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        learning_rate=2e-5,            
        warmup_ratio=0.1,              
        weight_decay=0.01,          
        seed=SEED,
        data_seed=SEED,                 
        report_to="none",
        logging_steps=50,
    )

    trainer = WeightedTrainer(
        model=model,
        args=args,
        train_dataset=train_hf,
        eval_dataset=test_hf,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],  
    )

    trainer.train()
    metrics = trainer.evaluate()
    print(f"\n[BERT fine-tuned] — test set evaluation: {metrics}")

    preds_out  = trainer.predict(test_hf)
    y_pred     = preds_out.predictions.argmax(axis=-1)
    y_test_arr = preds_out.label_ids
    print("\nPer-class report (BERT fine-tuned):")
    print(classification_report(y_test_arr, y_pred,
                                 target_names=["No Empathy", "Empathy"]))

    result = {
        "method":        "BERT fine-tuned",
        "cv_acc_mean":   np.nan, "cv_acc_std":   0,
        "cv_f1_mean":    np.nan, "cv_f1_std":    0,
        "cv_f1mac_mean": np.nan, "cv_f1mac_std": 0,
        "test_acc":      metrics.get("eval_accuracy", np.nan),
        "test_f1":       metrics.get("eval_f1",       np.nan),
        "test_f1_macro": metrics.get("eval_f1_macro", np.nan),
    }
    #return trainer and tokenizer so main() can reuse them for prediction
    return result, trainer, tokenizer


###############################################################################
# 8.  PREDICT UNLABELLED DATA WITH FINE-TUNED BERT
##################################################################################

def predict_unlabelled(
    path: str,
    trainer: "Trainer",
    tokenizer: "BertTokenizer",
    out_path: str = "predictions.csv",
    max_length: int = 512,
) -> pd.DataFrame:
    """
    Load an unlabelled CSV (with a pre-existing empty 'label' column),
    run the fine-tuned BERT trainer on it, and write predicted labels
    plus confidence probabilities back into the file.
    Saves:
      - label           : predicted class (0 = No Empathy, 1 = Empathy)
      - empathy_prob    : model's probability of class 1 (0.0 - 1.0)
    """
    df = pd.read_csv(path)
    df["seeker_clean"]   = df["seeker_post"].apply(clean_text)
    df["response_clean"] = df["response_post"].apply(clean_text)

    df["label"] = 0    #placeholder
    hf = Dataset.from_pandas(df[["seeker_clean", "response_clean", "label"]].reset_index(drop=True))

    def tokenize_fn(examples):
        return tokenizer(
            examples["seeker_clean"],
            examples["response_clean"],
            padding="max_length",
            truncation=True,
            max_length=max_length,
        )

    hf = hf.map(tokenize_fn, batched=True)
    hf = hf.rename_column("label", "labels")
    hf.set_format("torch", columns=["input_ids", "attention_mask", "token_type_ids", "labels"])

    preds_out   = trainer.predict(hf)
    logits      = preds_out.predictions #shape (N, 2)
    probs       = torch.softmax(torch.tensor(logits), dim=-1).numpy()
    pred_labels = logits.argmax(axis=-1)

    df["label"]        = pred_labels     
    df["empathy_prob"] = probs[:, 1].round(4)                 


    df = df.drop(columns=["seeker_clean", "response_clean"])
    df.to_csv(out_path, index=False)

    n_empathy    = (pred_labels == 1).sum()
    n_no_empathy = (pred_labels == 0).sum()
    print(f"\nPredictions on '{path}':")
    print(f"   No Empathy : {n_no_empathy} ({n_no_empathy/len(df):.1%})")
    print(f"   Empathy    : {n_empathy}    ({n_empathy/len(df):.1%})")
    print(f"   Saved to   : {out_path}")
    return df


###########################################################################
# 9.  RESULTS VISUALISATION
######################################################################

def plot_results(results: list[dict], out_dir: str = ".") -> None:
    res_df = pd.DataFrame(results)

    # CV results 
    cv_rows = res_df.dropna(subset=["cv_f1_mean"])
    if not cv_rows.empty:
        metrics  = ["cv_acc_mean", "cv_f1_mean", "cv_f1mac_mean"]
        m_labels = ["Accuracy", "F1", "F1-Macro"]
        err_cols = ["cv_acc_std",  "cv_f1_std",  "cv_f1mac_std"]
        x        = np.arange(len(cv_rows))
        width    = 0.2
        colors   = sns.color_palette("Set2", 4)
        fig, ax  = plt.subplots(figsize=(13, 5))
        for i, (m, ml, ec) in enumerate(zip(metrics, m_labels, err_cols)):
            ax.bar(x + i * width, cv_rows[m], width, label=ml,
                   color=colors[i], alpha=0.85,
                   yerr=cv_rows[ec], capsize=3, edgecolor="white")
        ax.set_xticks(x + width * 1.5)
        ax.set_xticklabels(cv_rows["method"], rotation=15, ha="right")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Score")
        ax.set_title("CV RESULTS (Training Set)",
                     fontweight="bold", fontsize=13)
        ax.axhline(0.5, color="grey", linestyle="--", linewidth=0.8, alpha=0.6)
        ax.legend()
        plt.tight_layout()
        plt.savefig(f"{out_dir}/08a_cv_comparison.png", dpi=150, bbox_inches="tight")
        plt.show(); plt.close()

    # Test-set results
    test_metrics = ["test_acc", "test_f1", "test_f1_macro"]
    test_labels  = ["Accuracy", "F1", "F1-Macro"]
    x      = np.arange(len(res_df))
    width  = 0.2
    colors = sns.color_palette("Set2", 4)
    fig, ax = plt.subplots(figsize=(13, 5))
    for i, (m, ml) in enumerate(zip(test_metrics, test_labels)):
        ax.bar(x + i * width, res_df[m], width, label=ml,
               color=colors[i], alpha=0.85, edgecolor="white")
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(res_df["method"], rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Test Set Results",
                 fontweight="bold", fontsize=13)
    ax.axhline(0.5, color="grey", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{out_dir}/08b_test_comparison.png", dpi=150, bbox_inches="tight")
    plt.show(); plt.close()

    print("\n── Final results table ───────────────────────────────────────────")
    cols = ["method",
            "cv_acc_mean", "cv_f1_mean", "cv_f1mac_mean",
            "test_acc", "test_f1", "test_f1_macro"]
    print(res_df[cols].round(4).to_string(index=False))


#############################################################################
# 9.  MAIN
##############################################################################

def main():
    TRAIN_PATH = "interpretations-reddit.csv"
    TEST_PATH  = "test_set_annotated_100.csv"
    OUT_DIR    = "empathy_plots"
    os.makedirs(OUT_DIR, exist_ok=True)

    # ── 1. Load data ──────────────────────────────────────────────────────────
    df_train = load_data(TRAIN_PATH)
    df_test  = load_test_data(TEST_PATH)

    # ── 2. EDA ────────────────────────────────────────────────────────────────
    eda(df_train, out_dir=OUT_DIR, dataset_name="Training Set")
    eda(df_test,  out_dir=OUT_DIR, dataset_name="Test Set")

    # ── 3. Linguistic features + significance (on training set only) ──────────
    # IMPORTANT: statistical significance is computed on the training set only.
    # The same selected feature columns are then extracted from the test set,
    # so there is no label leakage from the test set into feature selection.
    print("\n── Extracting linguistic features (training set)…")
    ling_feats_train = extract_linguistic_features(df_train)
    sig_df = statistical_significance(ling_feats_train, df_train["label"], out_dir=OUT_DIR)
    plot_feature_means(ling_feats_train, df_train["label"], out_dir=OUT_DIR)

    print("\n── Extracting linguistic features (test set)…")
    ling_feats_test = extract_linguistic_features(df_test)

    # Select only features that are statistically significant at p < 0.05
    # (determined on training data only).
    sig_cols = [
        c for c in sig_df[sig_df["significant_005"]]["feature"].tolist()
        if c in ling_feats_train.columns
    ]
    print(f"\n{len(sig_cols)} features significant at p < 0.05 → used for LR + Linguistic:")
    for c in sig_cols:
        print(f"  • {c}")

    # Guard: if no features survive the filter (e.g. very small dataset),
    # fall back to the full feature set with a warning.
    if len(sig_cols) == 0:
        print("  ⚠  No features passed p < 0.05 — falling back to all features.")
        sig_cols = list(ling_feats_train.columns)

    X_ling_train = ling_feats_train[sig_cols].values
    X_ling_test  = ling_feats_test[sig_cols].values

    y_train = df_train["label"].values
    y_test  = df_test["label"].values

    # ── 4. Logistic Regression experiments ────────────────────────────────────
    # FIX #1: BoW/TF-IDF pipelines are passed raw text strings; the vectorizer
    # is inside the pipeline and will be re-fitted inside each CV fold.
    results = []
    print("\n── Logistic Regression experiments (5-fold CV + test evaluation)…\n")

    results.append(train_and_evaluate_lr(
        X_ling_train, y_train, X_ling_test, y_test,
        name="LR + Linguistic",
        pipeline=make_dense_pipeline(),
    ))
    results.append(train_and_evaluate_lr(
        df_train["response_clean"].tolist(), y_train,
        df_test["response_clean"].tolist(),  y_test,
        name="LR + TF-IDF",
        pipeline=make_bow_pipeline("tfidf"),
    ))
    results.append(train_and_evaluate_lr(
        df_train["response_clean"].tolist(), y_train,
        df_test["response_clean"].tolist(),  y_test,
        name="LR + BoW",
        pipeline=make_bow_pipeline("count"),
    ))

    # ── 5. BERT embeddings → LR ───────────────────────────────────────────────
    if TRANSFORMERS_AVAILABLE:
        device = "cuda" if torch.cuda.is_available() else "cpu"

        print("\n── Extracting BERT [CLS] embeddings (training set)…")
        X_bert_train = get_bert_embeddings(
            df_train["seeker_clean"].tolist(),      # FIX: two sequences, not combined_clean
            df_train["response_clean"].tolist(),
            device=device,
        )
        print("── Extracting BERT [CLS] embeddings (test set)…")
        X_bert_test = get_bert_embeddings(
            df_test["seeker_clean"].tolist(),
            df_test["response_clean"].tolist(),
            device=device,
        )
        results.append(train_and_evaluate_lr(
            X_bert_train, y_train, X_bert_test, y_test,
            name="LR + BERT embeddings",
            pipeline=make_dense_pipeline(),
        ))

        # ── 6. Fine-tuned BERT ────────────────────────────────────────────────
        ft_result, bert_trainer, bert_tokenizer = finetune_bert(
            df_train, df_test, output_dir=f"{OUT_DIR}/bert_checkpoint"
        )
        if ft_result:
            results.append(ft_result)

        # ── 7. Predict unlabelled data with best model (fine-tuned BERT) ──────
        predict_unlabelled(
            path="test_set_cleaned.csv",
            trainer=bert_trainer,
            tokenizer=bert_tokenizer,
            out_path=f"{OUT_DIR}/test_set_predictions.csv",
        )
    else:
        print("\n⚠  BERT experiments skipped (transformers not available).")

    # ── 7. Plot and save results ───────────────────────────────────────────────
    plot_results(results, out_dir=OUT_DIR)
    sig_df.to_csv(f"{OUT_DIR}/feature_significance.csv", index=False)
    pd.DataFrame(results).to_csv(f"{OUT_DIR}/results_summary.csv", index=False)
    print(f"\n✓ All outputs saved to '{OUT_DIR}/'")



if __name__ == "__main__":
    main()