import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
import plotly.express as px

# Sample bio-polymer dataset
biopolymers_data = {
    'Polymer': ['PLA', 'PHA', 'PCL', 'PBS', 'PEO', 'Chitosan', 'Starch', 'Cellulose', 'PVA', 'Gelatin'],
    'Tg_C': [60, -40, -60, -30, -67, 120, -10, 150, 85, 0],
    'Tm_C': [170, 140, 60, 115, 65, None, None, 320, 230, None],
    'Degradation_Months': [6, 3, 24, 12, 6, 2, 1, 4, 18, 1],
    'Tensile_Strength_MPa': [50, 30, 20, 35, 15, 70, 10, 100, 30, 40],
    'Biodegradability': [8, 9, 7, 8, 6, 9, 10, 9, 5, 10],
    'Cost_USD_kg': [4, 8, 5, 3, 2, 6, 1, 2, 3, 4],
    'Applications': ['Packaging', 'Medical', 'Packaging', 'Packaging', 'Pharma', 'Biomed', 'Food', 'Packaging', 'Packaging', 'Biomed']
}

df = pd.DataFrame(biopolymers_data)

# Numeric features
features = ['Tg_C', 'Tm_C', 'Degradation_Months', 'Tensile_Strength_MPa', 'Biodegradability', 'Cost_USD_kg']

df_numeric = df[features].fillna(df[features].mean())
scaler = StandardScaler()
df_scaled = scaler.fit_transform(df_numeric)

st.title("🧪 AI-Based Bio-Polymer Recommendation System")
st.markdown("Interactive model recommending sustainable polymers based on your requirements")

# Sidebar inputs
st.sidebar.header("📊 Specify Requirements")
user_tg = st.sidebar.slider("Target Tg (°C)", -100, 200, 0)
user_tm = st.sidebar.slider("Target Tm (°C)", 0, 400, 150)
user_deg = st.sidebar.slider("Degradation (months)", 1, 36, 6)
user_strength = st.sidebar.slider("Tensile Strength (MPa)", 5, 150, 40)
user_bio = st.sidebar.slider("Biodegradability (1-10)", 1, 10, 8)
user_cost = st.sidebar.slider("Max Cost ($/kg)", 1, 15, 5)

importance = st.sidebar.multiselect(
    "Prioritize:", 
    features, 
    default=['Biodegradability', 'Cost_USD_kg']
)

# User profile
user_profile = np.array([user_tg, user_tm, user_deg, user_strength, user_bio, user_cost])
user_profile_scaled = scaler.transform(user_profile.reshape(1, -1))

# Similarity to each polymer (overall)
cos_sim = cosine_similarity(user_profile_scaled, df_scaled)[0]  # shape (10,)

# Feature distances (for weighting)
feature_distances = np.abs(df_scaled - user_profile_scaled)

# Build weight vector
weights = np.ones(len(features))
for i, feat in enumerate(features):
    if feat in importance:
        weights[i] = 1.5

# Weighted feature distance (smaller = better)
weighted_distance = feature_distances.dot(weights)

# Final score: similarity minus normalized distance
final_scores = cos_sim - (weighted_distance / weighted_distance.max())

# Top 5 recommendations
top_indices = np.argsort(final_scores)[::-1][:5]

st.header("🏆 Top Recommendations")

recommended_df = df.iloc[top_indices].copy()
recommended_df['Match_Score'] = (final_scores[top_indices] - final_scores.min()) / (
    final_scores.max() - final_scores.min()
) * 100

st.dataframe(
    recommended_df[
        ['Polymer', 'Applications', 'Match_Score', 'Tg_C', 'Tm_C', 'Degradation_Months', 'Cost_USD_kg']
    ].round(1),
    use_container_width=True
)

# Visualization
fig = px.scatter(
    recommended_df,
    x='Cost_USD_kg',
    y='Tensile_Strength_MPa',
    size='Match_Score',
    color='Biodegradability',
    hover_name='Polymer',
    size_max=30,
    title="Cost vs Strength Trade-off"
)
st.plotly_chart(fig, use_container_width=True)

# Detailed table
st.subheader("Detailed Properties")
st.table(
    recommended_df[
        ['Polymer', 'Tg_C', 'Tm_C', 'Degradation_Months', 
         'Tensile_Strength_MPa', 'Biodegradability', 'Cost_USD_kg']
    ].round(1)
)

# Download
csv = recommended_df.to_csv(index=False)
st.download_button("📥 Download Recommendations", csv, "biopolymer_recommendations.csv", "text/csv")
