import json
import re
from pathlib import Path
from threading import Lock

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DATA_FILE = "hadeethenc_data.json"
_index_lock = Lock()
_cached_index = None


def normalize_arabic(text):
    """
    تنظيف وتوحيد النص العربي قبل المقارنة.
    """

    if not text:
        return ""

    # إزالة التشكيل
    text = re.sub(r"[\u064B-\u065F\u0670]", "", text)

    # توحيد أشكال الألف
    text = re.sub(r"[إأآٱ]", "ا", text)

    # توحيد الياء والألف المقصورة
    text = text.replace("ى", "ي")

    # إزالة التطويل
    text = text.replace("ـ", "")

    # إزالة علامات الترقيم
    text = re.sub(r"[^\w\s]", " ", text)

    # توحيد المسافات
    text = re.sub(r"\s+", " ", text).strip()

    return text


def load_hadiths(path=None):
    with open(DATA_FILE if path is None else path, "r", encoding="utf-8") as file:
        return json.load(file)


def _dataset_key(path):
    stat = path.stat()
    return (str(path), stat.st_mtime_ns, stat.st_size)


def _get_index():
    global _cached_index
    # Publish a complete snapshot once. In-flight searches retain their snapshot
    # when a later request rebuilds the cache after a dataset change.
    with _index_lock:
        path = Path(DATA_FILE).resolve()
        while True:
            key = _dataset_key(path)
            if _cached_index is not None and _cached_index[0] == key:
                return _cached_index[1:]
            hadiths = load_hadiths(path)
            texts = [normalize_arabic(
                hadith.get("title", "") + " " + hadith.get("evidence", "")
            ) for hadith in hadiths]
            vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 5))
            vectors = vectorizer.fit_transform(texts)
            # Do not publish an index built while the file was changing.
            if _dataset_key(path) != key:
                continue
            _cached_index = (key, hadiths, vectorizer, vectors)
            return hadiths, vectorizer, vectors


def search_hadiths(query, top_k=5):

    hadiths, vectorizer, vectors = _get_index()
    normalized_query = normalize_arabic(query)

    query_vector = vectorizer.transform([normalized_query])

    similarities = cosine_similarity(
        query_vector,
        vectors
    ).flatten()

    best_indexes = similarities.argsort()[-top_k:][::-1]

    results = []

    for index in best_indexes:

        hadith = hadiths[index]

        results.append({
            "id": hadith["id"],
            "evidence": hadith["evidence"],
            "source_name": hadith["source_name"],
            "source_location": hadith["source_location"],
            "grade": hadith["grade"],
            "similarity": round(
                float(similarities[index]),
                4
            )
        })

    return results


if __name__ == "__main__":

    query = "خير الناس من يتعلم القرآن ويعلمه"

    results = search_hadiths(query, top_k=5)

    print("\n===== أفضل النتائج =====")

    for i, result in enumerate(results, start=1):

        print(f"\n--- النتيجة {i} ---")
        print("ID:", result["id"])
        print("الحديث:", result["evidence"])
        print("الدرجة:", result["grade"])
        print("التشابه:", result["similarity"])
