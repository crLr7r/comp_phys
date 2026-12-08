import requests
import pandas as pd
import os

SUBJECT = "laser cooling"

if __name__ == "__main__":
    os.chdir(os.path.abspath(os.path.dirname(__file__)))

    url = "https://api.openalex.org/works"

    sample_size = 1000
    per_page = 100

    # Ai에게 요구: OpenAlex API에서 연구 주제별로 연도당 최대 1000편의 논문을 수집하고 JSON으로 저장하는 반복문을 작성해달라고 함
    for year in range(2006, 2008):

        papers = []

        for page in range(1, sample_size // per_page + 1):

            params = {
                "search": SUBJECT,
                "filter": f"publication_year:{year}",
                "sample": sample_size,
                "seed": 42,
                "per_page": per_page,
                "page": page,
                "select": (
                    "id,title,publication_year,topics,"
                    "keywords,abstract_inverted_index"
                ),
            }

            response = requests.get(url, params=params)
            response.raise_for_status()

            results = response.json()["results"]

            if not results:
                break

            papers.extend(results)

        df = pd.DataFrame(papers)
        df = df.drop_duplicates(subset="id") if not df.empty else df

        df.to_json(f"data/{SUBJECT}_{year}.json")

        print(f"{year}: {len(df)} papers collected")