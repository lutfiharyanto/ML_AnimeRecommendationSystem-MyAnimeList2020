import sys
from pathlib import Path

import joblib
import streamlit as st

# To import a module from another folder on this Dir
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))
from model.CBFmodel import CBFmodel
from model.hybridModels import HybridRecommender

#Load all model artifacts and data once when the application starts.
# This will be Cached by Streamlit to avoid reloading with every user interaction.
@st.cache_resource
def load_all():
    ratings_path = ROOT_DIR / 'data' / 'processed' / 'subsetRatingsUsers_df.pkl'
    cbf_path = ROOT_DIR / 'model' / 'CBFmodel.pkl'
    cf_path = ROOT_DIR / 'model' / 'CFmodel.pkl'

    ratings = joblib.load(ratings_path)
    cbf = CBFmodel(cbf_data_path=str(cbf_path))
    svd = joblib.load(cf_path)
    hybrid = HybridRecommender(cbf, svd, ratings, alpha=0.6)
    return hybrid, cbf.anime

hybrid, anime_df = load_all()

st.title('Anime Recommendation System')

# User input
selected = st.multiselect(
    'Choose your favorite anime',
    options = anime_df['Name'].tolist()
)

if st.button('Recommdation'):
    if not selected:
        st.warning('Select at least one anime.')
    else:
        # Convert anime name (string) ->  MAL_ID (int) for model processing
        fav_ids = anime_df[anime_df['Name'].isin(selected)]['MAL_ID'].tolist()
        recs = hybrid.recommend(fav_ids, top_n=20)

        # Render the result to the UI
        for _, row in recs.iterrows():
            st.write(f"**{row['Name']}** ({row['Type']}) - {row['final_score']:.3f}")
            st.caption(f"{row['Genres']}")
            st.caption(f"{row['Synopsis']}")
            st.divider()




