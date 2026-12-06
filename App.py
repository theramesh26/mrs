import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

movies = [
    {"title": " RRR", "genre": "action drama freedom epic"},
    {"title": " Baahubali 2", "genre": "action fantasy epic drama"},
    {"title": "Baahubali", "genre": "action fantasy epic drama"},
    {"title": "Pushpa", "genre": "action mass crime drama"},
    {"title": "Pushpa 2", "genre": "action mass crime drama"},
    {"title": "Kalki 2898 AD", "genre": "action sci-fi fantasy epic"},
    {"title": "Salaar", "genre": "action mass thriller"},
    {"title": "Devara", "genre": "action mass drama"},
    {"title": "Ala Vaikunthapurramuloo", "genre": "comedy family drama romance"},
    {"title": "Jersey", "genre": "sports drama emotional"},
    {"title": "Arjun Reddy", "genre": "romance drama emotional"},
    {"title": "Eega", "genre": "fantasy action comedy"},
    {"title": "Sankranthiki Vasthunam", "genre": "comedy family drama"},
    {"title": "Hi Nanna", "genre": "romance family drama emotional"},
    {"title": "Tillu Square", "genre": "comedy crime romance"},
    {"title": "DJ Tillu", "genre": "comedy crime romance"},
    {"title": "Sita Ramam", "genre": "romance drama war"},
    {"title": "Hanu-Man", "genre": "action fantasy superhero"},
    {"title": "Guntur Kaaram", "genre": "action mass family"},
    {"title": "Aravinda Sametha", "genre": "action mass drama"},
    {"title": "Rangasthalam", "genre": "action drama village"},
    {"title": "Mahanati", "genre": "drama biography"},
    {"title": "F2", "genre": "comedy family drama"},
    {"title": "Sarileru Neekevvaru", "genre": "action comedy family"},
    {"title": "Bheemla Nayak", "genre": "action mass drama"},
    {"title": "Uppena", "genre": "romance drama village"},
    {"title": "Krack", "genre": "action mass police"},
    {"title": "Akhanda", "genre": "action mass fantasy"},
    {"title": "Veera Simha Reddy", "genre": "action mass family"},
    {"title": "Waltair Veerayya", "genre": "action mass comedy"},
]

df = pd.DataFrame(movies)
tfidf = TfidfVectorizer()
matrix = tfidf.fit_transform(df['genre'])
similarity = cosine_similarity(matrix)

def recommend(movie_name):
    movie_name = movie_name.strip().lower()
    matches = df[df['title'].str.strip().str.lower() == movie_name]
    if len(matches) == 0:
        print("\nEe movie list lo ledu.")
        return
    index = matches.index[0]
    scores = list(enumerate(similarity[index]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    print(f"\n'{df['title'][index]}' nachithe, neeku eevi nachuthayi:")
    for i in scores[1:6]:
        print("->", df['title'][i[0]])

print("=== Telugu Movie Recommendation System ===")
movie = input("Oka movie peru ivvu: ")
recommend(movie)