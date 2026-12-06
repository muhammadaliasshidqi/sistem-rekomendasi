"""
Data Loader untuk Spotify Dataset
Menangani loading dan preprocessing data
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import ast

class SpotifyDataLoader:
    """Load dan preprocess Spotify dataset"""
    
    def __init__(self, filepath='data_w_genres.csv'):
        self.filepath = filepath
        self.df = None
        self.df_normalized = None
        self.audio_features = [
            'acousticness', 'danceability', 'energy', 
            'instrumentalness', 'liveness', 'loudness',
            'speechiness', 'tempo', 'valence'
        ]
        
    def load_data(self):
        """Load dataset dari CSV"""
        try:
            self.df = pd.read_csv(self.filepath)
            print(f"✅ Dataset loaded: {len(self.df)} rows")
            return self.df
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            return None
    
    def parse_genres(self):
        """Parse kolom genres dari string ke list"""
        if self.df is None:
            raise ValueError("Data belum di-load. Call load_data() first!")
        
        def safe_parse(genre_str):
            try:
                # Parse string list ke Python list
                genres = ast.literal_eval(genre_str)
                return genres if genres else ['Unknown']
            except:
                return ['Unknown']
        
        self.df['genres_list'] = self.df['genres'].apply(safe_parse)
        self.df['primary_genre'] = self.df['genres_list'].apply(lambda x: x[0])
        print(f"✅ Genres parsed: {self.df['primary_genre'].nunique()} unique genres")
        
    def normalize_features(self):
        """Normalisasi audio features untuk similarity calculation"""
        if self.df is None:
            raise ValueError("Data belum di-load. Call load_data() first!")
        
        # Copy dataframe
        self.df_normalized = self.df.copy()
        
        # Standardize audio features
        scaler = StandardScaler()
        self.df_normalized[self.audio_features] = scaler.fit_transform(
            self.df[self.audio_features]
        )
        
        print(f"✅ Features normalized: {len(self.audio_features)} features")
        return self.df_normalized
    
    def get_genre_stats(self):
        """Statistik per genre"""
        if self.df is None:
            raise ValueError("Data belum di-load!")
        
        stats = self.df.groupby('primary_genre')[self.audio_features + ['popularity']].mean()
        stats['count'] = self.df.groupby('primary_genre').size()
        return stats.sort_values('count', ascending=False)
    
    def get_top_genres(self, n=20):
        """Get top N genres berdasarkan jumlah lagu"""
        if self.df is None:
            raise ValueError("Data belum di-load!")
        
        return self.df['primary_genre'].value_counts().head(n)
    
    def filter_by_genre(self, genre):
        """Filter dataset berdasarkan genre"""
        if self.df is None:
            raise ValueError("Data belum di-load!")
        
        mask = self.df['genres_list'].apply(lambda x: genre in x)
        return self.df[mask]
    
    def get_info(self):
        """Info dataset"""
        if self.df is None:
            return "Dataset belum di-load"
        
        info = {
            'total_songs': len(self.df),
            'total_artists': self.df['artists'].nunique(),
            'total_genres': self.df['primary_genre'].nunique(),
            'features': self.audio_features,
            'columns': list(self.df.columns)
        }
        return info


def load_spotify_data(filepath='data_w_genres.csv'):
    """Helper function untuk quick load"""
    loader = SpotifyDataLoader(filepath)
    loader.load_data()
    loader.parse_genres()
    loader.normalize_features()
    return loader


if __name__ == "__main__":
    # Test loading
    loader = load_spotify_data()
    print("\n📊 Dataset Info:")
    info = loader.get_info()
    for key, value in info.items():
        if key != 'columns':
            print(f"  {key}: {value}")
    
    print("\n🎵 Top 10 Genres:")
    print(loader.get_top_genres(10))
