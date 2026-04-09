import streamlit as st 
import joblib 
import re

#chargement du modele
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

#nettoyage

def clean_text(text):
    text = text.lower()
    text = re.sub(r'\W', ' ', text)
    return text

#interface 

st.title("Spam Classifier")
st.write("Copiez-collez votre message ci-dessous pour analyser s'il s'agit d'un SPAM ou d'un HAM.")

message = st.text_area("Message")

if st.button("analyser"):
    if message.strip() == "":
        st.warning("Veuillez entrer un message.")
    else:
        cleaned = clean_text(message)
        vec = vectorizer.transform([cleaned])
        prediction = model.predict(vec)[0]
        proba = model.predict_proba(vec)[0]
        
        st.write(f"**Prediction:** {'SPAM' if prediction == 1 else 'HAM'}")
        st.write(f"**Probabilité de SPAM:** {round(float(proba[1]) * 100, 2)}%")

        if prediction == 1:
            st.error("Ce message est probablement un SPAM.")
        else:
            st.success("Ce message est probablement un HAM.")

