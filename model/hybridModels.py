import pandas as pd


class HybridRecommender:
    def __init__(self, cbf_model, svd_model, rating_df, alpha=0.5):
        """
        Initialize the hybrid component.

        Args:
            cbf_model: CBFmodel instance.
            svd_model: Trained SVD model (surprise) — not yet used in guest mode.
            rating_df: User ratings DataFrame for fan-based CF.
            alpha: CF weight; default 0.5 (balanced).
        """
        self.cbf = cbf_model
        self.svd = svd_model # Reserved: not yet used in guest mode
        self.ratings = rating_df
        self.alpha = alpha

    # Generate recommendations based on the user's favorite anime.
    def recommend(self, fav_ids, top_n: int = 20):
        # Fallback: if the user does not select an anime, return the most popular anime in the dataset
        if not fav_ids:
            return self._trending(top_n)

        # Get the scores from both models separately
        cbf_df = self._get_cbf_scores(fav_ids)
        cf_df = self._get_cf_scores(fav_ids)

        # Combine and calculate the final score
        combined = self._merge_and_score(cbf_df, cf_df)
        combined = combined[~combined['MAL_ID'].isin(fav_ids)]

        # Return the top-N based on the highest final_score
        return combined.nlargest(top_n, 'final_score')

    def _get_cbf_scores(self, fav_ids):
        """
        Calculate the Content-Based score for each anime in `fav_ids`.
        For each favorite anime, retrieve the top n similar anime from the CBF model.
        If an anime appears across multiple `fav_ids`, aggregate the scores by averaging the similarity values.
        Normalize the scores to the [0, 1] range to match the CF scale.
        """
        results = []
        for aid in fav_ids:
            similar = self.cbf.get_similarity(aid, top_n=30)
            results.extend(similar)

        df = pd.DataFrame(results)
        df = df.groupby('anime_id')['similarity'].mean().reset_index()
        df['cbf_norm'] = self._normalize(df['similarity'])
        return df[['anime_id', 'cbf_norm']]

    def _get_cf_scores(self, fav_ids):
        """
        Calculate the Collaborative Filtering score using a fans-based approach.

        Workflow:
        1. Find users (fans) who gave a rating > 8 to the favorite anime.
        2. Aggregate other anime that these fans also like (excluding fav_ids).
        3. Filter: require a minimum of 3 fans per anime to reduce noise.
        4. Normalize avg_rating to the [0, 1] range.

        Note: This method does not use the SVD model accepted in __init__.
        """
        fans = self.ratings[
            (self.ratings['anime_id'].isin(fav_ids)) &
            (self.ratings['rating'] > 8)
        ]['user_id'].unique()

        # If there are no fans, the CF does not contribute → the system becomes CBF-only.
        if len(fans) == 0:
            return pd.DataFrame(columns=['anime_id', 'cf_norm'])

        # Find other anime that these fans also rate highly
        cf_recs = self.ratings[
            (self.ratings['user_id'].isin(fans)) &
            (~self.ratings['anime_id'].isin(fav_ids))
        ].groupby('anime_id').agg({
            'rating': 'mean',
            'user_id': 'count'
        }).reset_index()

        cf_recs.columns = ['anime_id', 'avg_rating', 'fan_count']
        # Noise reduction: only anime recommended by >= 3 fans
        cf_recs = cf_recs[cf_recs['fan_count'] >= 3]
        # Normalize to [0, 1] to balance with CBF
        cf_recs['cf_norm'] = self._normalize(cf_recs['avg_rating'])
        return cf_recs[['anime_id', 'cf_norm']]

    def _merge_and_score(self, cbf_df, cf_df):
        """
        Combine the CBF and CF scores, then calculate the weighted average.

        An outer join is used so that anime appearing in only one of the models are retained -
        (with missing values ​​filled as 0).
        """

        merged = cbf_df.merge(cf_df, on='anime_id', how='outer').fillna(0)
        # Weighted average: alpha for CF, (1-alpha) for CBF
        merged['final_score'] = (
            self.alpha * merged.get('cf_norm', 0) +
            (1 - self.alpha) * merged['cbf_norm']
        )
        # Join anime metadata for display purposes in the UI
        return merged.merge(
            self.cbf.anime[['MAL_ID', 'Name', 'Genres', 'Type', 'Synopsis']],
            left_on='anime_id', right_on='MAL_ID'
        )

    def _normalize(self, series: pd.Series):
        """
        Min-max normalization to the range [0, 1].
        If all values ​​are the same, return 0.0 to avoid division by zero.
        """
        min_val, max_val = series.min(), series.max()
        if max_val == min_val:
            return pd.Series([0.0] * len(series), index=series.index)
        return (series - min_val) / (max_val - min_val)

    def _trending(self, top_n: int):
        """
        Fallback when the user has not selected a favorite anime.
        Returns the most popular anime based on frequency of appearance in the ratings dataset.
        """
        popular_ids = self.ratings['anime_id'].value_counts().head(top_n).index
        trending = self.cbf.anime[self.cbf.anime['MAL_ID'].isin(popular_ids)][
            ['MAL_ID', 'Name', 'Genres', 'Type']
        ]
        trending['final_score'] = 0.0
        return trending

