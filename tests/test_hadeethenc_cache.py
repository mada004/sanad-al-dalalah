"""Offline cache checks against the original, uncached search algorithm."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import patch

import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import semantic_search


def record(identifier, text):
    return {
        "id": identifier, "title": text, "evidence": text,
        "source_name": "fixture", "source_location": "local fixture", "grade": "fixture",
    }


def uncached_search(path, query, top_k=5):
    # Keep the pre-cache algorithm as an independent compatibility baseline.
    hadiths = json.loads(Path(path).read_text(encoding="utf-8"))
    texts = [semantic_search.normalize_arabic(
        item.get("title", "") + " " + item.get("evidence", "")
    ) for item in hadiths]
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 5))
    vectors = vectorizer.fit_transform(texts)
    query_vector = vectorizer.transform([semantic_search.normalize_arabic(query)])
    similarities = cosine_similarity(query_vector, vectors).flatten()
    indexes = similarities.argsort()[-top_k:][::-1]
    return [{
        **{key: hadiths[index][key] for key in (
            "id", "evidence", "source_name", "source_location", "grade"
        )},
        "similarity": round(float(similarities[index]), 4),
    } for index in indexes]


class HadeethEncCacheTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory(prefix="sanad-cache-test-")
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "dataset.json"
        self.records = [record(1, "المكتبة مفتوحة للزوار"),
                        record(2, "المكتبة مغلقة يوم الجمعة"),
                        record(3, "القراءة نافعة للطلاب"),
                        record(4, "المكتبة مفتوحة للزوار")]
        self.write(self.records)
        for name, value in (("DATA_FILE", str(self.path)), ("_cached_index", None)):
            patcher = patch.object(semantic_search, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        http_patch = patch.object(requests.sessions.Session, "request",
                                  side_effect=AssertionError("External HTTP is forbidden."))
        self.http = http_patch.start()
        self.addCleanup(http_patch.stop)
        self.addCleanup(self.http.assert_not_called)
        model_patch = patch("ai_compare.ask_ai",
                            side_effect=AssertionError("Model calls are forbidden."))
        self.model = model_patch.start()
        self.addCleanup(model_patch.stop)
        self.addCleanup(self.model.assert_not_called)

    def write(self, records):
        self.path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")

    def test_repeated_searches_reuse_dataset_vectorizer_and_matrix(self):
        with patch.object(semantic_search, "load_hadiths", wraps=semantic_search.load_hadiths) as load:
            first = semantic_search.search_hadiths("المكتبة مفتوحة")
            snapshot = semantic_search._cached_index
            second = semantic_search.search_hadiths("المكتبة مفتوحة")
            semantic_search.search_hadiths("القراءة نافعة")
        load.assert_called_once()
        self.assertIs(semantic_search._cached_index, snapshot)
        self.assertEqual(first, second)

    def test_mtime_change_alone_rebuilds(self):
        semantic_search.search_hadiths("المكتبة")
        previous = semantic_search._cached_index
        stat = self.path.stat()
        os.utime(self.path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))
        semantic_search.search_hadiths("المكتبة")
        self.assertIsNot(semantic_search._cached_index, previous)
        self.assertEqual(semantic_search._cached_index[0][2], previous[0][2])

    def test_size_change_rebuilds_even_when_mtime_is_preserved(self):
        semantic_search.search_hadiths("المكتبة")
        previous = semantic_search._cached_index
        stat = self.path.stat()
        self.write(self.records + [record(5, "المكتبة مفتوحة مساء للزوار")])
        os.utime(self.path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        actual = semantic_search.search_hadiths("المكتبة")
        self.assertIsNot(semantic_search._cached_index, previous)
        self.assertEqual(semantic_search._cached_index[0][1], previous[0][1])
        self.assertEqual(actual, uncached_search(self.path, "المكتبة"))

    def test_path_change_rebuilds_with_identical_size_and_mtime(self):
        semantic_search.search_hadiths("المكتبة")
        previous = semantic_search._cached_index
        alternative = self.path.with_name("alternative.json")
        alternative.write_bytes(self.path.read_bytes().replace(b'"id": 1', b'"id": 9'))
        stat = self.path.stat()
        os.utime(alternative, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        with patch.object(semantic_search, "DATA_FILE", str(alternative)):
            actual = semantic_search.search_hadiths("المكتبة")
        self.assertIsNot(semantic_search._cached_index, previous)
        self.assertEqual(semantic_search._cached_index[0][1:], previous[0][1:])
        self.assertEqual(actual, uncached_search(alternative, "المكتبة"))

    def test_cached_and_uncached_results_match_including_ties_and_scores(self):
        for query in ("المكتبة مفتوحة للزوار", "الْقِرَاءَة نافعة", "موضوع غير موجود", ""):
            for top_k in (1, 3, 5):
                with self.subTest(query=query, top_k=top_k):
                    expected = uncached_search(self.path, query, top_k)
                    self.assertEqual(semantic_search.search_hadiths(query, top_k), expected)
                    self.assertEqual(semantic_search.search_hadiths(query, top_k), expected)

    def test_concurrent_initialization_builds_once(self):
        barrier = Barrier(8)

        def search(_):
            barrier.wait(timeout=10)
            return semantic_search.search_hadiths("المكتبة مفتوحة")

        with patch.object(semantic_search, "load_hadiths", wraps=semantic_search.load_hadiths) as load:
            with ThreadPoolExecutor(max_workers=8) as executor:
                results = list(executor.map(search, range(8)))
        load.assert_called_once()
        expected = uncached_search(self.path, "المكتبة مفتوحة")
        self.assertTrue(all(result == expected for result in results))

    def test_change_during_build_is_not_published_as_current_index(self):
        original_load = semantic_search.load_hadiths

        def changing_load(path):
            records = original_load(path)
            if len(records) == len(self.records):
                self.write(self.records + [record(5, "المكتبة مفتوحة مساء")])
            return records

        with patch.object(semantic_search, "load_hadiths", side_effect=changing_load) as load:
            actual = semantic_search.search_hadiths("المكتبة")
        self.assertEqual(load.call_count, 2)
        self.assertEqual(actual, uncached_search(self.path, "المكتبة"))

    def test_failed_build_does_not_publish_partial_cache(self):
        self.path.write_text("invalid JSON", encoding="utf-8")
        with self.assertRaises(json.JSONDecodeError):
            semantic_search.search_hadiths("المكتبة")
        self.assertIsNone(semantic_search._cached_index)
        self.write(self.records)
        self.assertEqual(semantic_search.search_hadiths("المكتبة"),
                         uncached_search(self.path, "المكتبة"))


if __name__ == "__main__":
    unittest.main()
