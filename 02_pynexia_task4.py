import math
import re
from typing import Dict, List, Tuple


MOVIES = [
    {
        "title": "Interstellar",
        "genres": "Sci-Fi Drama Adventure",
        "plot": "Explorers travel through a wormhole in space to save humanity.",
    },
    {
        "title": "Inception",
        "genres": "Sci-Fi Action Thriller",
        "plot": "A thief steals corporate secrets using dream-sharing technology.",
    },
    {
        "title": "The Dark Knight",
        "genres": "Action Crime Drama",
        "plot": "Batman faces a chaotic criminal mastermind terrorizing Gotham.",
    },
    {
        "title": "Arrival",
        "genres": "Sci-Fi Mystery Drama",
        "plot": "A linguist works to communicate with extraterrestrial visitors.",
    },
    {
        "title": "Parasite",
        "genres": "Thriller Drama",
        "plot": "A poor family schemes to infiltrate a wealthy household.",
    },
    {
        "title": "3 Idiots",
        "genres": "Comedy Drama",
        "plot": "Engineering students navigate friendship, pressure, and purpose.",
    },
    {
        "title": "The Martian",
        "genres": "Sci-Fi Adventure Drama",
        "plot": "An astronaut uses science and grit to survive alone on Mars.",
    },
    {
        "title": "Whiplash",
        "genres": "Music Drama",
        "plot": "A drummer pushes himself to the limit under a ruthless mentor.",
    },
]


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def compute_tfidf(docs: List[List[str]]) -> Tuple[List[Dict[str, float]], List[str]]:
    vocab = sorted({word for doc in docs for word in doc})
    num_docs = len(docs)
    idf: Dict[str, float] = {}

    for term in vocab:
        doc_freq = sum(1 for doc in docs if term in doc)
        idf[term] = math.log((1 + num_docs) / (1 + doc_freq)) + 1.0

    vectors: List[Dict[str, float]] = []
    for doc in docs:
        counts: Dict[str, int] = {}
        for word in doc:
            counts[word] = counts.get(word, 0) + 1
        total = max(len(doc), 1)
        vec = {term: (count / total) * idf[term] for term, count in counts.items()}
        vectors.append(vec)

    return vectors, vocab


def cosine_similarity(vec_a: Dict[str, float], vec_b: Dict[str, float]) -> float:
    common = set(vec_a) & set(vec_b)
    if not common:
        return 0.0
    dot = sum(vec_a[k] * vec_b[k] for k in common)
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def recommend_by_movie(title: str, top_n: int = 3) -> List[Tuple[str, float, str]]:
    title_map = {m["title"].lower(): idx for idx, m in enumerate(MOVIES)}
    key = title.strip().lower()
    if key not in title_map:
        return []

    corpus = [tokenize(f"{m['genres']} {m['genres']} {m['plot']}") for m in MOVIES]
    vectors, _ = compute_tfidf(corpus)
    target_idx = title_map[key]
    target_vec = vectors[target_idx]

    scored = []
    for idx, movie in enumerate(MOVIES):
        if idx == target_idx:
            continue
        score = cosine_similarity(target_vec, vectors[idx])
        scored.append((movie["title"], round(score, 3), movie["genres"]))

    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:top_n]


def recommend_by_preferences(preferences: str, top_n: int = 3) -> List[Tuple[str, float, str]]:
    corpus = [tokenize(f"{m['genres']} {m['genres']} {m['plot']}") for m in MOVIES]
    query_tokens = tokenize(preferences)
    vectors, _ = compute_tfidf(corpus + [query_tokens])

    doc_vectors = vectors[:-1]
    query_vec = vectors[-1]

    scored = []
    for movie, vec in zip(MOVIES, doc_vectors):
        score = cosine_similarity(query_vec, vec)
        scored.append((movie["title"], round(score, 3), movie["genres"]))

    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:top_n]


def main() -> None:
    print("=== Movie Recommendation System (TF-IDF + Cosine Similarity) ===")
    print("Available movies:", ", ".join(m["title"] for m in MOVIES))

    while True:
        print("\n1. Recommend similar to a movie")
        print("2. Recommend by genres/mood")
        print("3. Exit")
        choice = input("Choose (1-3): ").strip()

        if choice == "1":
            title = input("Enter a movie title: ").strip()
            recs = recommend_by_movie(title)
            if not recs:
                print("Movie not found in catalog. Check spelling from the list above.")
                continue
            print(f"\nTop picks similar to '{title}':")
            for movie_title, score, genres in recs:
                print(f"  - {movie_title} ({genres}) | similarity: {score}")

        elif choice == "2":
            prefs = input("Enter preferred genres/keywords (e.g., sci-fi space survival): ").strip()
            recs = recommend_by_preferences(prefs)
            print("\nRecommended for your taste:")
            for movie_title, score, genres in recs:
                print(f"  - {movie_title} ({genres}) | similarity: {score}")

        elif choice == "3":
            print("Done.")
            break
        else:
            print("Invalid option.")


if __name__ == "__main__":
    main()