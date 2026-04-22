import pandas as pd
import numpy as np
import ast
import pickle
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.stem.porter import PorterStemmer
import os

def fetch_data():
    print("Downloading nltk data...")
    nltk.download('punkt')
    nltk.download('punkt_tab')
    print("Fetching data from URLs...")
    # Using verified public raw GitHub URLs for the TMDB 5000 dataset
    movies_url = "https://raw.githubusercontent.com/missvicki/TMDb-movie-data/master/tmdb_5000_movies.csv"
    credits_url = "https://raw.githubusercontent.com/missvicki/TMDb-movie-data/master/tmdb_5000_credits.csv"
    
    movies = pd.read_csv(movies_url)
    credits = pd.read_csv(credits_url)
    return movies, credits

def convert(obj):
    L = []
    for i in ast.literal_eval(obj):
        L.append(i['name'])
    return L

def convert3(obj):
    L = []
    counter = 0
    for i in ast.literal_eval(obj):
        if counter != 3:
            L.append(i['name'])
            counter += 1
        else:
            break
    return L

def fetch_director(obj):
    L = []
    for i in ast.literal_eval(obj):
        if i['job'] == 'Director':
            L.append(i['name'])
            break
    return L

def preprocess_data(movies, credits):
    print("Preprocessing data...")
    # Merge on title
    movies = movies.merge(credits, on='title')
    
    # Selected columns
    # genres, id, keywords, title, overview, cast, crew
    movies = movies[['movie_id', 'title', 'overview', 'genres', 'keywords', 'cast', 'crew']]
    movies.dropna(inplace=True)
    
    movies['genres'] = movies['genres'].apply(convert)
    movies['keywords'] = movies['keywords'].apply(convert)
    movies['cast'] = movies['cast'].apply(convert3)
    movies['crew'] = movies['crew'].apply(fetch_director)
    
    movies['overview'] = movies['overview'].apply(lambda x: x.split())
    
    # Remove spaces
    movies['genres'] = movies['genres'].apply(lambda x: [i.replace(" ", "") for i in x])
    movies['keywords'] = movies['keywords'].apply(lambda x: [i.replace(" ", "") for i in x])
    movies['cast'] = movies['cast'].apply(lambda x: [i.replace(" ", "") for i in x])
    movies['crew'] = movies['crew'].apply(lambda x: [i.replace(" ", "") for i in x])
    
    movies['tags'] = movies['overview'] + movies['genres'] + movies['keywords'] + movies['cast'] + movies['crew']
    
    new_df = movies[['movie_id', 'title', 'tags']]
    new_df['tags'] = new_df['tags'].apply(lambda x: " ".join(x))
    new_df['tags'] = new_df['tags'].apply(lambda x: x.lower())
    
    return new_df

ps = PorterStemmer()

def stem(text):
    y = []
    for i in text.split():
        y.append(ps.stem(i))
    return " ".join(y)

def build_model(new_df):
    print("Building similarity model...")
    new_df['tags'] = new_df['tags'].apply(stem)
    
    cv = CountVectorizer(max_features=5000, stop_words='english')
    vectors = cv.fit_transform(new_df['tags']).toarray()
    
    similarity = cosine_similarity(vectors)
    return similarity

def save_model(new_df, similarity):
    print("Saving models...")
    if not os.path.exists('models'):
        os.makedirs('models')
    
    pickle.dump(new_df, open('models/movies.pkl', 'wb'))
    pickle.dump(similarity, open('models/similarity.pkl', 'wb'))
    print("All models saved successfully.")

if __name__ == "__main__":
    movies_df, credits_df = fetch_data()
    processed_df = preprocess_data(movies_df, credits_df)
    similarity_matrix = build_model(processed_df)
    save_model(processed_df, similarity_matrix)
