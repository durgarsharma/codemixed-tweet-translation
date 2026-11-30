import re

import pandas as pd

from config import *
from common import DEVANAGARI, has_devanagari, load_base

URL = re.compile(r"https?://\S+|www\.\S+")
MENTION = re.compile(r"@\w+")
HASHTAG = re.compile(r"#\w+")
TOKEN = re.compile(r"[ऀ-ॿ]+|[A-Za-z]+(?:['’][A-Za-z]+)?")
LATIN = re.compile(r"[A-Za-z]")
MIN_ROMAN_HINDI = 2

NAME_TOKENS = {
    "virat", "kohli", "harmanpreet", "kaur", "vijender", "vijendar", "singh", "sarita", "devi",
    "sushil", "kumar", "sakshi", "malik", "bajrang", "punia", "vinesh", "phogat", "rohit",
    "sharma", "dhoni", "india", "indian",
}

ROMAN_HINDI = {
    "hai", "hain", "hoon", "nahi", "nahin", "nhi", "kya", "kyun", "kyu", "kyon", "aur", "bhi",
    "toh", "tha", "thi", "hoga", "hogi", "honge", "raha", "rahe", "rahi", "gaya", "gayi", "gaye",
    "kar", "karo", "karna", "karne", "karenge", "kiya", "kiye", "ka", "ki", "ke", "ko", "se",
    "mein", "mai", "hum", "humko", "tum", "tumhe", "aap", "aapko", "mujhe", "mera", "meri",
    "mere", "tera", "teri", "tere", "uska", "uski", "uske", "unka", "unki", "unke", "apna",
    "apni", "apne", "yeh", "ye", "woh", "wo", "yahan", "wahan", "jo", "kab", "kaun",
    "kaise", "kahan", "kuch", "koi", "sab", "bahut", "bohot", "bahot", "accha", "acha", "achha",
    "bura", "bhai", "yaar", "dost", "kal", "aaj", "abhi", "lekin", "magar", "pe", "liye", "wala",
    "wali", "wale", "chahiye", "sirf", "bas", "zyada", "jyada", "desh", "jeet", "jeeta", "haar",
    "khel", "khiladi", "pehle", "baad", "sath", "saath", "log", "logon", "hamare", "hamari",
    "humare", "inka", "inki", "iska", "iski", "isko", "isse", "usse", "tak", "phir", "shukriya",
    "dhanyavaad", "badhai", "mubarak", "sahi", "galat", "sach", "jhooth",
}


def analyse(text):
    stripped = URL.sub(" ", str(text))
    stripped = MENTION.sub(" ", stripped)
    stripped = HASHTAG.sub(" ", stripped)
    devanagari = 0
    roman_hindi = 0
    english = 0
    for token in TOKEN.findall(stripped):
        if DEVANAGARI.match(token):
            devanagari += 1
            continue
        lowered = token.lower().replace("’", "'")
        if lowered in NAME_TOKENS:
            continue
        if lowered in ROMAN_HINDI:
            roman_hindi += 1
        else:
            english += 1
    counted = roman_hindi if roman_hindi >= MIN_ROMAN_HINDI else 0
    english_total = english + (roman_hindi - counted)
    hindi_total = devanagari + counted
    if hindi_total == 0 and english_total == 0:
        lid_class = "no_text"
    elif hindi_total == 0:
        lid_class = "english"
    elif english_total == 0:
        lid_class = "hindi"
    else:
        lid_class = "code_mixed"
    denominator = hindi_total + english_total
    cmi = 100.0 * (1.0 - max(hindi_total, english_total) / denominator) if denominator else 0.0
    return {
        "n_devanagari": devanagari,
        "n_roman_hindi": counted,
        "n_english": english_total,
        "cmi": round(cmi, 2),
        "lid_class": lid_class,
        "roman_script_hindi": counted > 0 and devanagari == 0,
    }


def legacy_type(text):
    text = str(text)
    hindi = has_devanagari(text)
    latin = bool(LATIN.search(text))
    if hindi and latin:
        return "code-mixed"
    if hindi:
        return "hindi"
    if latin:
        return "english"
    return "other"


def main():
    base = load_base("full")
    duplicates = int(base["tweet_id"].duplicated().sum())
    base = base.drop_duplicates("tweet_id").reset_index(drop=True)
    features = pd.DataFrame([analyse(t) for t in base["raw_content"]])
    features.insert(0, "tweet_id", base["tweet_id"].values)
    features["legacy_type"] = [legacy_type(t) for t in base["raw_content"]]
    features["legacy_cm"] = [has_devanagari(t) for t in base["raw_content"]]
    if "athlete_display_name" in base.columns:
        features["athlete_display_name"] = base["athlete_display_name"].values
    features.to_csv(OUT / "lid.csv", index=False)

    total = len(features)
    print(f"tweets analysed: {total} (duplicate ids dropped: {duplicates})")
    summary = (
        features["lid_class"].value_counts().rename("n").to_frame().assign(pct=lambda d: (100 * d["n"] / total).round(2))
    )
    print("\nnew language-id classes")
    print(summary.to_string())
    legacy = features["legacy_type"].value_counts().rename("n").to_frame().assign(
        pct=lambda d: (100 * d["n"] / total).round(2)
    )
    print("\nlegacy script-presence classes (experiment1)")
    print(legacy.to_string())
    print("\nlegacy class x new class")
    print(pd.crosstab(features["legacy_type"], features["lid_class"], margins=True).to_string())
    print(f"\nroman-script Hindi tweets (invisible to the legacy detector): {int(features['roman_script_hindi'].sum())}")
    if "athlete_display_name" in features.columns:
        by_athlete = pd.crosstab(features["athlete_display_name"], features["lid_class"], normalize="index").mul(100).round(1)
        print("\nnew classes by athlete (% of tweets)")
        print(by_athlete.to_string())
        by_athlete.to_csv(RESULTS / "lid_by_athlete.csv")
    summary.to_csv(RESULTS / "lid_summary.csv")
    pd.crosstab(features["legacy_type"], features["lid_class"], margins=True).to_csv(RESULTS / "lid_legacy_crosstab.csv")

    sample = features.merge(base[["tweet_id", "raw_content"]], on="tweet_id")
    parts = []
    for _, group in sample.groupby("lid_class"):
        parts.append(group.sample(n=min(50, len(group)), random_state=SEED))
    validation = pd.concat(parts)[["tweet_id", "raw_content", "lid_class"]].copy()
    validation["manual_class"] = ""
    validation.to_csv(RESULTS / "lid_validation_sample.csv", index=False)
    print(f"\nwrote {len(validation)} tweets for manual validation to results/lid_validation_sample.csv")


if __name__ == "__main__":
    main()
