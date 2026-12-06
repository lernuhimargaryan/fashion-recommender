import gzip
import json

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

project = Path(__file__).resolve().parent

st.set_page_config(page_title="Fashion Recommender")
st.title("Fashion Recommender")
st.caption("Pre-2023 5-core catalog")


@st.cache_data(show_spinner="Loading the product catalog…")
def load_popular_products():
    with np.load(
        project / "raw_catalog_2022_popularity.npz", allow_pickle=False
    ) as saved:
        product_ids = saved["item_ids"]
        popularity = saved["popularity"]

    core_ids = set()
    for chunk in pd.read_csv(
        project / "Clothing_Shoes_and_Jewelry.csv.gz",
        usecols=["parent_asin"],
        dtype={"parent_asin": str},
        chunksize=500_000,
    ):
        core_ids.update(chunk["parent_asin"].dropna().unique())

    positions = np.flatnonzero(pd.Index(product_ids).isin(core_ids))
    order = np.lexsort((
        product_ids[positions],
        -popularity[positions, 3],  # Break ties using full-year review counts.
        -popularity[positions, 2],  # Rank by reviews in the last 180 days.
    ))
    return product_ids[positions[order]]


@st.cache_data(show_spinner="Finding product photos and titles…")
def load_product_details(product_ids):
    metadata = project / "meta_Clothing_Shoes_and_Jewelry.jsonl.gz"
    if not metadata.is_file():
        metadata = Path.home() / "Downloads" / metadata.name

    remaining = set(product_ids)
    details = {}

    with gzip.open(metadata, "rt", encoding="utf-8") as source:
        for line in source:
            product = json.loads(line)
            product_id = product.get("parent_asin")
            if product_id not in remaining:
                continue

            photos = [
                photo for photo in (product.get("images") or [])
                if isinstance(photo, dict)
            ]
            photos.sort(key=lambda photo: photo.get("variant") != "MAIN")
            image_url = next(
                (
                    url
                    for photo in photos
                    for url in (photo.get("large"), photo.get("hi_res"), photo.get("thumb"))
                    if isinstance(url, str) and url.startswith("https://")
                ),
                None,
            )

            details[product_id] = (product.get("title") or product_id, image_url)
            remaining.remove(product_id)
            if not remaining:
                break

    return details

@st.cache_resource(show_spinner="Loading saved shopper histories and catalog…")
def load_demo():
    with np.load(project / "test_5core_profiles_v1.npz", allow_pickle=False) as saved:
        profiles = {key: saved[key] for key in (
            "users", "items", "liked", "offsets", "targets"
        )}

    with np.load(project / "raw_catalog_2022_popularity.npz", allow_pickle=False) as saved:
        ids = saved["item_ids"]
        popularity = saved["popularity"]

    popular_ids = load_popular_products()
    popular_rows = pd.Index(ids).get_indexer(popular_ids)
    assert len(popular_rows) == 700_711 and (popular_rows >= 0).all()
    return profiles, ids, popularity, popular_rows


@st.cache_resource(show_spinner="Loading the personalized ranker and search index…")
def load_personalized(core_rows, catalog_size):
    import faiss
    from scipy.sparse import csr_matrix, load_npz
    from xgboost import XGBRanker

    index = faiss.read_index(str(project / "raw_pre2023_5core_ivf_sq8.faiss"))
    index.nprobe = 16
    assert index.ntotal == len(core_rows)

    model = XGBRanker()
    model.load_model(str(project / "lambdamart_ranker.ubj"))
    assert model.get_booster().num_features() == 13

    semantic = np.load(
        project / "raw_catalog_semantic_aligned.npy", mmap_mode="r"
    )
    links = load_npz(project / "raw_catalog_2022_co_likes.npz").tocsr()

    folder = project / "raw_catalog_tfidf_aligned"
    lexical = csr_matrix(
        tuple(np.load(folder / f"{name}.npy", mmap_mode="r")
              for name in ("data", "indices", "indptr")),
        shape=(catalog_size, 60_000),
        copy=False,
    )
    return (
        index, model, semantic, lexical, links,
        lexical[core_rows].T.tocsr(),
        links[core_rows].T.tocsr(),
    )


def sparse_top200(scores, core_rows, reviewed):
    products = core_rows[scores.indices]
    keep = (scores.data > 0) & ~np.isin(products, reviewed)
    products = products[keep]
    values = scores.data[keep]
    return products[np.lexsort((products, -values))[:200]]


def personalized_rank(reviewed, liked, popular, popularity, core_rows, catalog_size):
    from scipy.sparse import csr_matrix

    index, model, semantic, lexical, links, terms, shoppers = load_personalized(
        core_rows, catalog_size
    )
    candidates = [popular]
    related = None

    if len(liked):
        query = semantic[liked].mean(axis=0)
        if np.any(query):
            _, neighbors = index.search(
                np.ascontiguousarray(query[None, :]), 200 + len(reviewed)
            )
            found = neighbors[0]
            candidates.append(
                found[(found >= 0) & ~np.isin(found, reviewed)][:200]
            )

        profile = csr_matrix(lexical[liked].sum(axis=0))
        candidates.append(sparse_top200(profile @ terms, core_rows, reviewed))

        weights = csr_matrix(
            np.full((1, len(liked)), 1 / len(liked), dtype=np.float32)
        )
        related = weights @ links[liked]
        candidates.append(sparse_top200(related @ shoppers, core_rows, reviewed))

    pool = np.unique(np.concatenate(candidates))
    features = np.zeros((len(pool), 13), dtype=np.float32)
    features[:, :5] = popularity[pool]
    features[:, 5] = np.log1p(len(liked))

    if len(liked):
        text_scores = (lexical[pool] @ lexical[liked].T).toarray()
        semantic_scores = semantic[pool] @ semantic[liked].T

        for column, scores in ((6, text_scores), (9, semantic_scores)):
            features[:, column] = scores.mean(axis=1)
            features[:, column + 1] = scores.max(axis=1)
            features[:, column + 2] = scores[:, 0]

        features[:, 12] = (related @ links[pool].T).toarray().ravel()

    model_order = np.lexsort((pool, -model.predict(features)))
    pop_order = np.lexsort((pool, -popularity[pool, 3], -popularity[pool, 2]))

    model_rank = np.empty(len(pool), dtype=int)
    pop_rank = np.empty(len(pool), dtype=int)
    model_rank[model_order] = np.arange(1, len(pool) + 1)
    pop_rank[pop_order] = np.arange(1, len(pool) + 1)
    hybrid_score = 0.5 / (60 + model_rank) + 0.5 / (60 + pop_rank)
    hybrid_order = np.lexsort((pool, -hybrid_score))

    return pool, model_order, hybrid_order


try:
    profiles, ids, popularity, popular_rows = load_demo()
except FileNotFoundError as error:
    st.error(f"Missing project file: {error.filename}")
    st.stop()

# Offer five saved shoppers with at least one liked product.
liked_prefix = np.r_[0, np.cumsum(profiles["liked"], dtype=np.int64)]
like_counts = np.diff(liked_prefix[profiles["offsets"]])
demo_shoppers = np.flatnonzero(like_counts > 0)[:5].tolist()

selection_mode = st.radio(
    "Choose a shopper",
    ["Demo profiles", "Look up by profile number"],
    horizontal=True,
)

if selection_mode == "Demo profiles":
    shopper = st.selectbox(
        "Demo shopper",
        demo_shoppers,
        format_func=lambda row: f"Shopper {demo_shoppers.index(row) + 1}",
    )
    st.caption(f"Saved profile #{shopper + 1:,}")
else:
    offsets = profiles["offsets"]
    review_counts = np.diff(offsets)

    # Count 4–5-star reviews in each shopper's saved history.
    liked = np.asarray(profiles["liked"], dtype=bool)
    cumulative_likes = np.r_[0, np.cumsum(liked, dtype=np.int64)]
    liked_counts = np.diff(cumulative_likes[offsets])

    count_type = st.radio(
        "Count reviews by",
        ["All past reviews", "Only 4–5-star reviews"],
        horizontal=True,
    )
    counts = liked_counts if count_type == "Only 4–5-star reviews" else review_counts

    history_filter = st.radio(
        "How many reviews?",
        ["Any", "Exactly 4", "Exactly 5", "6 or more"],
        horizontal=True,
    )

    if history_filter == "Any":
        profile_number = st.number_input(
            "Saved profile number",
            min_value=1,
            max_value=len(profiles["users"]),
            value=1,
            step=1,
        )
    else:
        matches = {
            "Exactly 4": counts == 4,
            "Exactly 5": counts == 5,
            "6 or more": counts >= 6,
        }
        matching_profiles = np.flatnonzero(matches[history_filter]) + 1

        if len(matching_profiles) == 0:
            st.info("No saved shoppers match this filter.")
            st.stop()

        profile_number = st.selectbox(
            "Choose a matching shopper",
            matching_profiles[:50].tolist(),
            format_func=lambda number: (
                f"Profile {number} · {review_counts[number - 1]} past reviews"
                f" · {liked_counts[number - 1]} rated 4–5 stars"
            ),
            key=f"profile_{count_type}_{history_filter}",
        )
        st.caption(f"Showing up to 50 of {len(matching_profiles):,} matching profiles.")

    shopper = int(profile_number) - 1
method = st.radio(
    "Recommendation method",
    ["Recent popularity", "LambdaMART", "50/50 hybrid"],
    horizontal=True,
)

start, stop = profiles["offsets"][shopper:shopper + 2]
reviewed = profiles["items"][start:stop]
liked = pd.unique(reviewed[profiles["liked"][start:stop]])

with st.expander(f"Past history · {len(reviewed)} reviews"):
    st.dataframe({
        "Product ID": ids[reviewed],
        "Rated 4 or 5 stars": profiles["liked"][start:stop],
    }, hide_index=True)

if st.button("Generate 10 recommendations", type="primary"):
    popular = popular_rows[:400 + len(reviewed)]
    popular = popular[~np.isin(popular, reviewed)][:400]
    shortlist = None

    if method == "Recent popularity":
        recommended = popular[:10]
    else:
        try:
            shortlist, model_order, hybrid_order = personalized_rank(
                reviewed, liked, popular, popularity,
                np.sort(popular_rows), len(ids),
            )
        except (FileNotFoundError, ImportError) as error:
            st.error(str(error))
            st.stop()

        order = model_order if method == "LambdaMART" else hybrid_order
        recommended = shortlist[order[:10]]
        st.caption(f"Candidates shortlisted: {len(shortlist):,}")

    product_ids = tuple(str(item) for item in ids[recommended])
    try:
        details = load_product_details(product_ids)
    except FileNotFoundError:
        st.warning("Product metadata is missing. Showing product IDs.")
        details = {}

    st.subheader("Top 10 recommendations")
    for start in range(0, len(product_ids), 3):
        columns = st.columns(3)
        for rank, (column, product_id) in enumerate(
            zip(columns, product_ids[start:start + 3]), start=start + 1
        ):
            title, image_url = details.get(product_id, (product_id, None))
            with column:
                if image_url:
                    st.image(image_url, width=180)
                st.write(f"{rank}. {title}")
                st.caption(product_id)

    with st.expander("Reveal the later-liked product"):
        target = profiles["targets"][shopper]
        st.write(f"Held-out product ID: `{ids[target]}`")
        if target in recommended:
            rank = int(np.flatnonzero(recommended == target)[0]) + 1
            st.success(f"Hit at rank {rank}.")
        elif shortlist is not None and target not in shortlist:
            st.write("Miss: the target never reached the shortlist.")
        elif shortlist is not None:
            st.write("Miss: the target was shortlisted but ranked outside the top 10.")
        else:
            st.write("Miss: the target was outside the popularity top 10.")