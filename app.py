from flask import Flask, render_template, request, jsonify
import pickle
import pandas as pd
import requests
from fuzzywuzzy import process
import os

app = Flask(__name__)

import os
import subprocess

# Ensure models exist, if not run processor
if not os.path.exists('models/movies.pkl') or not os.path.exists('models/similarity.pkl'):
    print("Models not found. Running processor.py...")
    subprocess.run(["python", "processor.py"], check=True)

# Load models
movies = pickle.load(open('models/movies.pkl', 'rb'))
similarity = pickle.load(open('models/similarity.pkl', 'rb'))

TMDB_API_KEY = "8265bd1679663a7ea12ac168da84d2e8" # Placeholder API Key

def fetch_poster(movie_id):
    url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={TMDB_API_KEY}&language=en-US"
    try:
        data = requests.get(url, timeout=5).json()
        poster_path = data.get('poster_path')
        if poster_path:
            full_path = "https://image.tmdb.org/t/p/w500/" + poster_path
            return full_path
    except Exception as e:
        print(f"Error fetching poster: {e}")
    return "https://via.placeholder.com/500x750?text=No+Poster+Available"

def recommend(movie):
    # Fuzzy matching to handle spelling mistakes
    movie_list = movies['title'].values
    match = process.extractOne(movie, movie_list)
    
    if match and match[1] > 60:  # Threshold for matching
        matched_movie = match[0]
        index = movies[movies['title'] == matched_movie].index[0]
        distances = sorted(list(enumerate(similarity[index])), reverse=True, key=lambda x: x[1])
        
        recommended_movie_names = []
        recommended_movie_posters = []
        
        # We want top 5, but skip the first one if it's the movie itself
        count = 0
        for i in distances:
            if count >= 5:
                break
            
            movie_idx = i[0]
            # Optional: skip exact match if needed (sometimes index 0 is the movie itself)
            # if movies.iloc[movie_idx].title == matched_movie:
            #     continue
            
            recommended_movie_names.append(movies.iloc[movie_idx].title)
            recommended_movie_posters.append(fetch_poster(movies.iloc[movie_idx].movie_id))
            count += 1
            
        return recommended_movie_names, recommended_movie_posters, matched_movie
    else:
        return [], [], None

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/recommend', methods=['POST'])
def get_recommendations():
    movie_name = request.form.get('movie_name')
    if not movie_name:
        return jsonify({'error': 'No movie name provided'}), 400
        
    names, posters, matched = recommend(movie_name)
    
    if not matched:
        return jsonify({'error': 'Movie not found in our database'}), 404
        
    return jsonify({
        'matched_movie': matched,
        'recommendations': [{'name': n, 'poster': p} for n, p in zip(names, posters)]
    })

if __name__ == '__main__':
    app.run(debug=True)
