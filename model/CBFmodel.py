import joblib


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
