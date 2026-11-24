import joblib
import pandas as pd

RESULT_COLUMNS = ['MAL_ID', 'Name', 'Genres', 'Type', 'Studios', 'Source', 'Synopsis', 'score']


class CBFmodel:
    def __init__(self, cbf_data_path: str):
        data = joblib.load(cbf_data_path)
        self.CosSime = data['CosineSim']
        self.anime = data['Datas']

    def get_similarity(self, anime_id: int, top_n: int = 30):
        # Find the row index in the DataFrame that matches 'MAL_ID'
        idx = self.anime[self.anime['MAL_ID'] == anime_id].index
        if len(idx) == 0:
            return []

        idx = idx[0]
        # Get the similarity score of the anime relative to other anime
        sim_scores = list(enumerate(self.CosSime[idx]))
        # Sort in descending order based on similarity
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        sim_scores = sim_scores[1:top_n+1]

        return [{
            'anime_id': int(self.anime.iloc[i]['MAL_ID']),
            'similarity': float(score)
         }for i, score in sim_scores
        ]

    def recommend(self, fav_ids, top_n: int = 20, candidate_pool: int = 30,
                  exclude_favorites: bool = True):
        """
        Recommend anime based on one or more favorite anime.

        Feature weights are already baked into the precomputed cosine similarity
        matrix, so scores are used as-is without re-weighting or normalization.
        Candidates from every favorite are aggregated with the mean raw similarity,
        which keeps strong matches above merely similar ones.

        Returns an empty DataFrame with `RESULT_COLUMNS` when there is nothing to
        recommend, so callers always receive the same shape.
        """
        if not fav_ids or top_n <= 0:
            return pd.DataFrame(columns=RESULT_COLUMNS)

        fav_ids = {int(aid) for aid in fav_ids}

        candidates = []
        for aid in fav_ids:
            candidates.extend(self.get_similarity(aid, top_n=candidate_pool))

        if not candidates:
            return pd.DataFrame(columns=RESULT_COLUMNS)

        scores = (
            pd.DataFrame(candidates)
            .groupby('anime_id', as_index=False)['similarity']
            .mean()
        )

        if exclude_favorites:
            scores = scores[~scores['anime_id'].isin(fav_ids)]

        if scores.empty:
            return pd.DataFrame(columns=RESULT_COLUMNS)

        # Join anime metadata for display purposes in the UI
        recs = scores.merge(
            self.anime[['MAL_ID', 'Name', 'Genres', 'Type', 'Studios', 'Source', 'Synopsis']],
            left_on='anime_id', right_on='MAL_ID', how='inner'
        ).rename(columns={'similarity': 'score'})

        return recs.nlargest(top_n, 'score')[RESULT_COLUMNS].reset_index(drop=True)
