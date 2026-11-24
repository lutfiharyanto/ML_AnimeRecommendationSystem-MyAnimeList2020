import sys
from pathlib import Path

import streamlit as st

# To import a module from another folder on this Dir
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))
from model.CBFmodel import CBFmodel

# Load the model artifact once when the application starts.
# This will be Cached by Streamlit to avoid reloading with every user interaction.
@st.cache_resource
def load_model():
    cbf_path = ROOT_DIR / 'model' / 'CBFmodel.pkl'
    return CBFmodel(cbf_data_path=str(cbf_path))


cbf = load_model()
anime_df = cbf.anime

st.title('Anime Recommendation System')

# User input
selected = st.multiselect(
    'Choose your favorite anime',
    options = anime_df['Name'].tolist()
)

if st.button('Recommend'):
    if not selected:
        st.warning('Select at least one anime.')
    else:
        # Convert anime name (string) -> MAL_ID (int) for model processing
        fav_ids = anime_df[anime_df['Name'].isin(selected)]['MAL_ID'].tolist()
        recs = cbf.recommend(fav_ids, top_n=20)

        if recs.empty:
            st.info('No recommendations found for the selected anime.')
        else:
            # Render the result to the UI
            for _, row in recs.iterrows():
                st.write(f"**{row['Name']}** ({row['Type']}) - {row['score']:.3f}")
                st.caption(f"{row['Genres']}")
                # Studios and Source are display-only metadata, so hide placeholders.
                meta = ' · '.join(
                    value for value in (row['Studios'], row['Source'])
                    if str(value).strip() and str(value).strip().lower() != 'unknown'
                ) or '-'
                st.caption(meta)
                st.caption(f"{row['Synopsis']}")
                st.divider()
