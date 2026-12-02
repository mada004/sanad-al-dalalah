import re

import requests
from bs4 import BeautifulSoup


def search_dorar(query):
    try:
        response = requests.get(
            "https://dorar.net/dorar_api.json",
            params={"skey": query},
            headers={"User-Agent": "Sanad-Al-Dalalah/1.0"},
            timeout=10
        )

        response.raise_for_status()

        data = response.json()
        html = data["ahadith"]["result"]
        if not isinstance(html, str):
            return []
    except (requests.RequestException, ValueError, KeyError, TypeError):
        # Dorar is optional: let analysis continue with other retrieved evidence.
        return []

    soup = BeautifulSoup(html, "html.parser")

    results = []

    for hadith in soup.find_all(class_="hadith"):

        # Dorar numbers its result list ("1 - ..."); the number is not part of the narration.
        # Joining HTML fragments also leaves spaces before punctuation ("دَرَجةً  .").
        text = re.sub(r"\s+", " ", hadith.get_text(" ", strip=True))
        text = re.sub(r"\s+([.,،؛:!?؟»)])", r"\1", re.sub(r"^\d+\s*-\s*", "", text))
        text = re.sub(r"(?<!\.)\.\.$", ".", text)

        info = hadith.find_next(class_="hadith-info")

        info_text = ""
        if info:
            info_text = info.get_text(" ", strip=True)

        if text:
            results.append({
                "evidence": text,
                "source_name": "Dorar.net",
                "source_location": info_text
            })

        if len(results) == 5:
            break

    return results

def show_results(query):
    results = search_dorar(query)

    for i, result in enumerate(results, start=1):
        print(f"\n===== النتيجة {i} =====")
        print("الدليل:", result["evidence"])
        print("المصدر:", result["source_name"])
        print("المعلومات:", result["source_location"])
