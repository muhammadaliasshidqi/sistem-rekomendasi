"""
FastAPI Backend for Music Recommendation System - Fixed Version
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from data_loader import load_spotify_data
from recommender import MusicRecommender
import uvicorn
import pandas as pd

# Initialize FastAPI
app = FastAPI(title="Music Recommender API", version="2.0.0")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load data
print("🎵 Loading Spotify dataset...")
loader = load_spotify_data()
recommender = MusicRecommender(loader)
recommender.build_similarity_matrix()
print("✅ API ready!")

# Pydantic models
class CustomFeaturesRequest(BaseModel):
    acousticness: float = 0.5
    danceability: float = 0.5
    energy: float = 0.5
    instrumentalness: float = 0.5
    liveness: float = 0.5
    loudness: float = -10.0
    speechiness: float = 0.5
    tempo: float = 120.0
    valence: float = 0.5

@app.get("/")
def root():
    return {"message": "Music Recommender API", "status": "online"}

@app.get("/api/dataset-info")
def get_dataset_info():
    """Dataset statistics"""
    df = loader.df
    return {
        "total_songs": len(df),
        "total_genres": df['primary_genre'].nunique() if 'primary_genre' in df.columns else len(df),
        "total_artists": df['artists'].nunique() if 'artists' in df.columns else len(df),
        "audio_features": loader.audio_features
    }

@app.get("/api/genres")
def get_genres():
    """Get all genres"""
    df = loader.df
    if 'primary_genre' in df.columns:
        genres = sorted(df['primary_genre'].unique().tolist())
    else:
        # Fallback: use artists as genres if no genre column
        genres = sorted(df['artists'].unique().tolist()[:100])  # Limit to 100
    return {"genres": genres}

@app.get("/api/top-genres")
def get_top_genres(limit: int = 20):
    """Top genres by count"""
    df = loader.df
    if 'primary_genre' in df.columns:
        top = df['primary_genre'].value_counts().head(limit)
    else:
        # Fallback
        top = df['artists'].value_counts().head(limit)
    
    result = [{"genre": genre, "count": int(count)} for genre, count in top.items()]
    return {"genres": result}

@app.get("/api/recommend/artist/{artist_name}")
def recommend_by_artist(artist_name: str):
    """Recommend based on artist"""
    try:
        recs = recommender.get_recommendations_by_name(artist_name, n=10)
        
        if recs is None or len(recs) == 0:
            raise HTTPException(404, f"Artist '{artist_name}' not found")
        
        recommendations = []
        for _, row in recs.iterrows():
            recommendations.append({
                "name": row['artists'],
                "artists": row['artists'],
                "queried_artist": artist_name,
                "year": 2020,  # Default year
                "genre": row.get('primary_genre', 'Unknown'),
                "similarity": float(row.get('similarity_score', 0)),
                "energy": float(row.get('energy', 0)),
                "danceability": float(row.get('danceability', 0)),
                "valence": float(row.get('valence', 0)),
            })
        
        return {"recommendations": recommendations}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, str(e))

@app.get("/api/recommend/genre/{genre}")
def recommend_by_genre(genre: str, limit: int = 15):
    """Recommend by genre"""
    try:
        recs = recommender.get_recommendations_by_genre(genre, n=limit)
        
        if recs is None or len(recs) == 0:
            raise HTTPException(404, f"Genre '{genre}' not found")
        
        recommendations = []
        for _, row in recs.iterrows():
            recommendations.append({
                "name": row['artists'],
                "artists": row['artists'],
                "year": 2020,
                "genre": genre,
                "energy": float(row.get('energy', 0)),
                "danceability": float(row.get('danceability', 0)),
                "valence": float(row.get('valence', 0)),
            })
        
        return {"recommendations": recommendations}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, str(e))

@app.post("/api/recommend/features")
def recommend_by_features(request: CustomFeaturesRequest):
    """Recommend by custom features"""
    try:
        feature_dict = request.dict()
        recs = recommender.get_recommendations_by_features(feature_dict, n=10)
        
        recommendations = []
        for _, row in recs.iterrows():
            recommendations.append({
                "name": row['artists'],
                "artists": row['artists'],
                "year": 2020,
                "similarity": float(row.get('similarity_score', 0)),
                "energy": float(row.get('energy', 0)),
                "danceability": float(row.get('danceability', 0)),
                "valence": float(row.get('valence', 0)),
            })
        
        return {"recommendations": recommendations}
    except Exception as e:
        raise HTTPException(500, str(e))

@app.get("/api/analytics/genre-stats")
def get_genre_stats():
    """Genre statistics"""
    df = loader.df
    if 'primary_genre' in df.columns:
        genre_col = 'primary_genre'
    else:
        genre_col = 'artists'  # Fallback
    
    genre_counts = df[genre_col].value_counts()
    
    return {
        "total_genres": len(genre_counts),
        "avg_songs_per_genre": float(genre_counts.mean()),
        "max_songs_in_genre": int(genre_counts.max()),
        "min_songs_in_genre": int(genre_counts.min()),
    }

@app.get("/api/analytics/feature-distribution/{feature}")
def get_feature_distribution(feature: str):
    """Feature distribution"""
    if feature not in loader.audio_features:
        raise HTTPException(400, f"Invalid feature: {feature}")
    
    df = loader.df
    values = df[feature].dropna()
    
    # Create bins
    bins = pd.cut(values, bins=10).value_counts().sort_index()
    
    return {
        "feature": feature,
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(values.min()),
        "max": float(values.max()),
        "bins": list(range(10)),
        "counts": [int(x) for x in bins.values]
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
