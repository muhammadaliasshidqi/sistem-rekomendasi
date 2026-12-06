"""
Music Recommendation Engine
Content-based filtering menggunakan cosine similarity
"""

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class MusicRecommender:
    """Sistem rekomendasi musik berbasis content-based filtering"""
    
    def __init__(self, data_loader):
        self.loader = data_loader
        self.df = data_loader.df
        self.df_normalized = data_loader.df_normalized
        self.audio_features = data_loader.audio_features
        self.similarity_matrix = None
        
    def build_similarity_matrix(self):
        """Build cosine similarity matrix untuk semua lagu"""
        print("🔧 Building similarity matrix...")
        
        # Ambil audio features yang sudah dinormalisasi
        features_matrix = self.df_normalized[self.audio_features].values
        
        # Hitung cosine similarity
        self.similarity_matrix = cosine_similarity(features_matrix)
        
        print(f"✅ Similarity matrix built: {self.similarity_matrix.shape}")
        return self.similarity_matrix
    
    def get_recommendations_by_index(self, song_index, n=10, genre_filter=None):
        """
        Dapatkan rekomendasi berdasarkan index lagu
        
        Args:
            song_index: Index lagu di dataframe
            n: Jumlah rekomendasi
            genre_filter: Filter genre tertentu (optional)
        
        Returns:
            DataFrame dengan rekomendasi
        """
        if self.similarity_matrix is None:
            self.build_similarity_matrix()
        
        # Ambil similarity scores
        sim_scores = list(enumerate(self.similarity_matrix[song_index]))
        
        # Sort berdasarkan similarity (descending)
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        
        # Skip index 0 (lagu itu sendiri), ambil n+1 untuk jaga-jaga
        sim_scores = sim_scores[1:n+50]  # Ambil lebih banyak untuk filtering
        
        # Ambil indices
        song_indices = [i[0] for i in sim_scores]
        
        # Buat result dataframe
        recommendations = self.df.iloc[song_indices].copy()
        recommendations['similarity_score'] = [i[1] for i in sim_scores]
        
        # Filter by genre jika diminta
        if genre_filter:
            recommendations = recommendations[
                recommendations['genres_list'].apply(lambda x: genre_filter in x)
            ]
        
        # Return top n
        return recommendations.head(n)
    
    def get_recommendations_by_name(self, artist_name, n=10, genre_filter=None):
        """
        Rekomendasi berdasarkan nama artist
        
        Args:
            artist_name: Nama artist
            n: Jumlah rekomendasi
            genre_filter: Filter genre (optional)
        """
        # Cari artist
        matches = self.df[self.df['artists'].str.contains(artist_name, case=False, na=False)]
        
        if len(matches) == 0:
            return None
        
        # Ambil yang paling populer dari artist tersebut
        song_index = matches['popularity'].idxmax()
        
        return self.get_recommendations_by_index(song_index, n, genre_filter)
    
    def get_recommendations_by_genre(self, genre, n=10, sort_by='popularity'):
        """
        Rekomendasi lagu-lagu top dari genre tertentu
        
        Args:
            genre: Genre musik
            n: Jumlah rekomendasi
            sort_by: Sortir berdasarkan kolom ('popularity', 'valence', dll)
        """
        # Filter by genre
        genre_songs = self.loader.filter_by_genre(genre)
        
        if len(genre_songs) == 0:
            return None
        
        # Sort dan return top n
        return genre_songs.sort_values(sort_by, ascending=False).head(n)
    
    def get_recommendations_by_features(self, feature_values, n=10):
        """
        Rekomendasi berdasarkan nilai audio features custom
        
        Args:
            feature_values: Dict dengan audio features
                           {'danceability': 0.8, 'energy': 0.9, ...}
            n: Jumlah rekomendasi
        """
        # Buat vector dari input features
        input_vector = np.array([
            feature_values.get(feat, self.df[feat].mean()) 
            for feat in self.audio_features
        ]).reshape(1, -1)
        
        # Normalize input vector
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        scaler.fit(self.df[self.audio_features])
        input_normalized = scaler.transform(input_vector)
        
        # Hitung similarity dengan semua lagu
        features_matrix = self.df_normalized[self.audio_features].values
        similarities = cosine_similarity(input_normalized, features_matrix)[0]
        
        # Sort dan ambil top n
        top_indices = similarities.argsort()[-n:][::-1]
        
        recommendations = self.df.iloc[top_indices].copy()
        recommendations['similarity_score'] = similarities[top_indices]
        
        return recommendations
    
    def get_similar_artists(self, artist_name, n=10):
        """Cari artist yang mirip berdasarkan audio features"""
        # Ambil semua lagu dari artist
        artist_songs = self.df[
            self.df['artists'].str.contains(artist_name, case=False, na=False)
        ]
        
        if len(artist_songs) == 0:
            return None
        
        # Hitung rata-rata audio features artist ini
        avg_features = artist_songs[self.audio_features].mean()
        
        # Cari lagu-lagu mirip
        recommendations = self.get_recommendations_by_features(
            avg_features.to_dict(), 
            n=n*5  # Ambil lebih banyak
        )
        
        # Filter: exclude artist yang sama, group by artist
        recommendations = recommendations[
            ~recommendations['artists'].str.contains(artist_name, case=False, na=False)
        ]
        
        # Group by artist, ambil yang paling populer per artist
        result = recommendations.groupby('artists').first().reset_index()
        
        return result.head(n)


if __name__ == "__main__":
    from data_loader import load_spotify_data
    
    print("Loading data...")
    loader = load_spotify_data()
    
    print("\nInitializing recommender...")
    recommender = MusicRecommender(loader)
    
    print("\nTesting recommendations...")
    # Test by artist
    recs = recommender.get_recommendations_by_name("Taylor Swift", n=5)
    if recs is not None:
        print("\n🎵 Recommendations for Taylor Swift fans:")
        print(recs[['artists', 'primary_genre', 'popularity', 'similarity_score']].head())
