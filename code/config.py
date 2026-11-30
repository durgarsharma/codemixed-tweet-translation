import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = Path(os.environ.get("REPRO_RAW", ROOT / "data" / "raw"))
OUT = Path(os.environ.get("REPRO_OUT", ROOT / "out"))
SENTIMIX_DIR = Path(os.environ.get("REPRO_SENTIMIX", ROOT / "data" / "sentimix"))
RESULTS = OUT / "results"
LLM_DIR = OUT / "llm"
MODELS_DIR = OUT / "models"

for _directory in (OUT, RESULTS, LLM_DIR, MODELS_DIR, SENTIMIX_DIR):
    _directory.mkdir(parents=True, exist_ok=True)

SEED = 42
N_BOOT = 10000
LABELS = ["positive", "neutral", "negative"]
LABEL_TO_ID = {label: index for index, label in enumerate(LABELS)}
ID_TO_LABEL = {index: label for label, index in LABEL_TO_ID.items()}
VADER_THRESHOLD = 0.05
BATCH_SIZE = 16
MAX_LENGTH = 512

FULL_TABLE = RAW / "xlm-roberta_results_clean.csv"
LEGACY_XLM = RAW / "xlm-roberta_results_clean.csv"
LEGACY_MBERT = RAW / "mbert_results_clean.csv"

ENCODERS = {
    "xlmr": {"hf_id": "cardiffnlp/twitter-xlm-roberta-base-sentiment", "mapper": "names"},
    "mbert": {"hf_id": "nlptown/bert-base-multilingual-uncased-sentiment", "mapper": "stars"},

}