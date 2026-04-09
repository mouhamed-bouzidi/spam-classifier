import pandas as pd
import re
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score 
from sklearn.metrics import classification_report



# Chargement
df = pd.read_csv("data/spam.csv", encoding="latin-1")
df = df[['spamORham', 'Message']]
df.columns = ['label', 'text']

# ✅ Un seul map ici
df['label'] = df['label'].map({'ham': 0, 'spam': 1})
df = df.dropna(subset=['label'])
df['label'] = df['label'].astype(int)

# Nettoyage
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\W', ' ', text)
    return text

df["text"] = df["text"].apply(clean_text)


# Split
X_train, X_test, y_train, y_test = train_test_split(df["text"], df["label"], test_size=0.2)

# Vectorisation
vectorizer = TfidfVectorizer(max_features=5000
                             
)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Modèle
model = LogisticRegression(class_weight="balanced",C=5)
#model = MultinomialNB()
#model = RandomForestClassifier()




model.fit(X_train_vec, y_train)

# Évaluation
y_pred = model.predict(X_test_vec)
print("accuracy:", accuracy_score(y_test, y_pred))

# Sauvegarde
joblib.dump(model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl") 


# Rapport de classification
print("\n=== Rapport de classification ===")
#print(classification_report(y_test, y_pred, target_names=["ham", "spam"]))

# Test avec tes propres messages
mes_messages = [
    "Congratulations! , click here to claim",
    "Hey, are we still meeting tomorrow?",
    "URGENT: Your bank account has been compromised, call now!",
    "Can you send me the homework please?",
]

print("\n=== Test de tes messages ===")
for msg in mes_messages:
    msg_clean = clean_text(msg)
    msg_vec = vectorizer.transform([msg_clean])
    prediction = model.predict(msg_vec)[0]
    proba = model.predict_proba(msg_vec)[0]
    label = "SPAM" if prediction == 1 else "HAM"
    print(f"[{label}] ({proba[1]*100:.1f}% spam) → {msg}")



