# Movie Recommendation System

A complete Machine Learning project that recommends similar movies based on content tags. Built with Flask, scikit-learn, and the TMDB dataset.

## Features
- **Content-Based Filtering**: Uses genres, keywords, cast, and crew to find similarities.
- **Fuzzy Search**: Handles spelling mistakes in movie names.
- **Modern UI**: Premium dark theme with responsive design.
- **Movie Posters**: Integrated with TMDB API for high-quality posters.
- **Production Ready**: Optimized for deployment on Render/Heroku.

## Tech Stack
- **Backend**: Flask, Python
- **ML Libraries**: pandas, scikit-learn, nltk, fuzzywuzzy
- **Frontend**: Bootstrap 5, Custom CSS, jQuery
- **Deployment**: Gunicorn

## How to Run Locally
1. Clone the repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the processor script to generate models (only needs to be done once):
   ```bash
   python processor.py
   ```
4. Start the Flask app:
   ```bash
   python app.py
   ```
5. Open `http://127.0.0.1:5000` in your browser.

## Deployment on Render
1. Connect your GitHub repository to Render.
2. Choose **Web Service**.
3. Use the following settings:
   - **Runtime**: `Python 3`
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `gunicorn app:app`
   
> [!TIP]
> The application will automatically run `processor.py` on the first startup if the model files are missing. Alternatively, you can use `pip install -r requirements.txt && python processor.py` as your Build Command.
