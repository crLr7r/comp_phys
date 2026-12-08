from collections import Counter
import pickle
from rapidfuzz import fuzz
from itertools import combinations

# AI활용: fuzz 모델을 사용하여 비슷한 단어들을 전부 추출한 후, ai에게 넘겨서 실제 물리적 의미가 겹치는 것들만 텍스트로 받아옴
synonyms = {
    "scanning tunneling microscope": "scanning tunneling microscopy",
    "stm": "scanning tunneling microscopy",
    "hopg": "highly oriented pyrolytic graphite",
    "carbon nanotube": "carbon nanotubes",
    "highly ordered pyrolytic graphite": "highly oriented pyrolytic graphite",
    "boron carbon nitride": "boron carbonitride",
    "electron transport": "electronic transport",
    "zeeman-effect background correction": "zeeman background correction",
    "microwave plasma chemical vapor deposition": "microwave plasma enhanced chemical vapor deposition",
    "scanning tunneling microscopy imaging": "scanning tunneling microscopy",
    "mathematical modeling": "mathematical model",
    "kinetic modeling": "kinetic model",
    "laser vaporization": "laser evaporation",
    "electrical transport": "electronic transport",
    "double cantilever beam test": "double cantilever beam",
    "fullerene thin films": "fullerene films",
    "laser raman spectroscopy": "raman spectroscopy",
    "electron energy loss spectra": "electron energy loss spectroscopy",
    "auger electron spectra": "auger electron spectroscopy",
    "photoelectron spectra": "photoelectron spectroscopy",
    "high-temperature superconductivity": "high-temperature superconductors",
    "diamond-like carbon films": "diamond-like carbon",
    "hydrogenated amorphous carbon films": "hydrogenated amorphous carbon",
    "conducting polymer films": "conducting polymers"
}

SUBJECT = "graphite"

def normalize_keyword(keywords):
    keywords = {k.lower().strip() for k in keywords} # set를 사용해서 중복 제거
    keywords = {synonyms.get(k,k) for k in keywords}
    keywords.discard(SUBJECT.lower().strip())  # 공통으로 존재하는 keyword는 배제

    return keywords

# Ai에게 요구: RapidFuzz 문자열 유사도가 threshold 이상인 keyword 쌍을 찾아 유사도 순으로 정렬하는 함수를 작성해달라고 함
def find_synonyms(keywords, threshold=85):

    candidates = []

    for k1, k2 in combinations(sorted(keywords), 2):

        score = fuzz.ratio(k1, k2)

        if score >= threshold:
            candidates.append((k1, k2, score))

    return sorted(candidates, key=lambda x: x[2], reverse=True)

if __name__ == "__main__":
    total_count = Counter()

    # Ai에게 요구: 저장된 연도별 network의 keyword 빈도를 합산하는 반복문을 작성해달라고 함
    for year in range(1990, 2009):
        with open(f"networks/graphite_{year}.pkl", "rb") as f:
            data = pickle.load(f)

        total_count.update(data["node_count"])

    keywords = {
        k for k, v in total_count.items()
        if v >= 5
    }

    candidates = find_synonyms(keywords)

    for k1, k2, score in candidates:
        print(f"{score:.1f}: {k1} | {k2}")