from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

reviews = [
    'This movie was fantastic! A must-watch.',
    'I didn\'t enjoy this movie at all.',
    'Amazing storyline and great acting!',
    'The plot was dull and predictable.',
    'Loved the cinematography! Highly recommended.',
    'Absolutely terrible waste of time.',
    'Best film I\'ve seen in years!',
    'Boring and poorly written script.',
    'Outstanding performances by the cast.',
    'Couldn\'t even finish watching it.',
    'Visually stunning and emotionally powerful.',
    'Disappointed by the weak dialogue.',
    'A masterpiece of modern cinema!',
    'Complete disappointment from start to finish.',
    'Gripping storyline kept me on edge.',
    'Predictable and forgettable movie.',
    'Brilliant direction and compelling narrative.',
    'Not worth your time at all.',
    'The soundtrack was incredible and moving.',
    'The pacing was too slow, I almost fell asleep.',
    'A classic comedy that made me laugh hard.',
    'Horrible acting and cheap special effects.',
    'Truly a heartwarming experience.',
    'I regret buying the ticket.',
    'An utter failure in storytelling.',
    'Simply superb, I will watch it again.',
    'Lacked depth and character development.',
    'A cinematic gem!'
]

labels = [
    'positive', 'negative', 'positive', 'negative', 'positive',
    'negative', 'positive', 'negative', 'positive', 'negative',
    'positive', 'negative', 'positive', 'negative', 'positive',
    'negative', 'positive', 'negative', 'positive', 'negative', 
    'positive', 'negative', 'positive', 'negative', 'negative',
    'positive', 'negative', 'positive'
]

vectorizer = CountVectorizer()
x = vectorizer.fit_transform(reviews)

x_train, x_test, y_train, y_test = train_test_split(x, labels, test_size=0.2, random_state=42)

model = MultinomialNB()
model.fit(x_train, y_train)

y_pred = model.predict(x_test)
accuracy = accuracy_score(y_test, y_pred)

print(f'Accuracy: {accuracy * 100:.2f}%')

if accuracy > 0.8:
  print('Good vibes. Book the ticket!')
else:
  print('Needs more work!')
