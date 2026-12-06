# Fashion Recommender

A Streamlit app that recommends 10 products to returning shoppers using Amazon Clothing, Shoes and Jewelry review histories. Compare a recent-popularity baseline, a personalized LambdaMART ranker, and a 50/50 hybrid on the same shopper.

## Run the app on Windows

1. Open the project folder containing `app.py` in VS Code.
2. Open **Terminal → New Terminal** and use PowerShell. The commands below use Python 3.14.
3. Install the dependencies.

   ```powershell
   py -3.14 -m pip install streamlit numpy pandas faiss-cpu scipy xgboost
   ```

4. Copy the matching model and data files from the original project run into the locations listed below.
5. Start Streamlit from the project folder.

   ```powershell
   py -3.14 -m streamlit run app.py
   ```

   Open the local URL printed in the terminal if the browser does not open automatically.

## Model and data files

Place these files next to `app.py`, preserving the subfolder paths.

| File | Used for |
|---|---|
| `Clothing_Shoes_and_Jewelry.csv.gz` | 5-core product IDs for all methods |
| `raw_catalog_2022_popularity.npz` | Product IDs and popularity features for all methods |
| `test_5core_profiles_v1.npz` | Saved shopper histories and held-out products for the demo |
| `raw_pre2023_5core_ivf_sq8.faiss` | Semantic candidate search for LambdaMART and the hybrid |
| `lambdamart_ranker.ubj` | Trained LambdaMART model |
| `raw_catalog_semantic_aligned.npy` | Product text embeddings for LambdaMART and the hybrid |
| `raw_catalog_2022_co_likes.npz` | Co-like data for LambdaMART and the hybrid |
| `raw_catalog_tfidf_aligned/data.npy`, `indices.npy`, `indptr.npy` | Three arrays in the same subfolder for TF-IDF search and scoring |
| `meta_Clothing_Shoes_and_Jewelry.jsonl.gz` | Optional product titles and photo URLs. The app also checks your Downloads folder. Without this file, it shows product IDs. |

Use the saved artifacts from the same preprocessing run because their product rows must line up. The app loads these files at runtime. For setup from a fresh clone, the matching files must also be available to the person running it. Their download location or exact reproduction steps still need to be documented.

## Try the demo

1. Select a **Demo profile** or choose **Look up by profile number**. In lookup mode, you can filter by all past reviews or only 4–5-star reviews.
2. Select a recommendation method and click **Generate 10 recommendations**.
3. Open **Reveal the later-liked product** to see whether the recommendation was a hit. For LambdaMART and the hybrid, a miss shows whether the target was absent from the shortlist or ranked outside the top 10.
4. Keep the shopper fixed and change the method to compare recommendations.

## How recommendations are generated

- **Recent popularity** ranks products by review counts in the last 180 days of the training period, breaking ties with full-year counts.
- **LambdaMART** ranks a shortlist built from recent popularity, semantic similarity, TF-IDF similarity, and co-likes. Its personalized signals use products the shopper previously rated 4 or 5 stars.
- **50/50 hybrid** combines the LambdaMART and recent-popularity ranks on the same shortlist using equal-weight reciprocal rank fusion. All methods exclude products the shopper already reviewed.

## Held-out test results

All methods used the same 43,602 eligible returning shoppers and one later-liked target per shopper. The full 5-core evaluation used a pre-2023 catalog of 700,711 products. The sampled evaluation supplied the target alongside 100 sampled alternatives.

| Method | Full 5-core HR@10 | Sampled HR@10 | Sampled AUC |
|---|---:|---:|---:|
| Recent popularity | **1.5573%** | 73.4852% | 0.9231 |
| LambdaMART | 1.0986% | 72.1733% | 0.9140 |
| 50/50 hybrid | 1.3348% | **74.2948%** | **0.9236** |

Hit Rate@10 is the share of shoppers whose held-out product appears in the top 10. It equals Recall@10 here because each shopper has one target. Recent popularity had the highest full-catalog hit rate. The hybrid had the highest sampled hit rate, where the target was already in the candidate list. In the full-catalog test, the personalized shortlist contained only **8.5157%** of targets before reranking.
