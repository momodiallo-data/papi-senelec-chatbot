import os
import re

import faiss
import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer
from langchain_groq import ChatGroq


st.set_page_config(
    page_title="Papi — Assistant client Senelec",
    page_icon="👨🏾‍💻",
    layout="centered",
)

SYNONYMES = {
    "crédit": ["solde", "consulter"],
    "verifier": ["consulter", "controler"],
    "vérifier": ["consulter", "contrôler"],
    "recharger": ["achat", "token"],
    "panne": ["coupure", "incident"],
}


@st.cache_resource
def initialiser_assistant():
    # 1. Charger la base de connaissances
    with open("senelec_info.txt", "r", encoding="utf-8") as f:
        texte = f.read()

    passages = [
        p.strip()
        for p in re.split(r"\n\s*\n", texte)
        if p.strip()
    ]

    # Regrouper chaque en-tête DOCUMENT avec le passage qui le suit
    chunks = []
    i = 0
    while i < len(passages):
        passage = passages[i]

        if passage.startswith("DOCUMENT :") and i + 1 < len(passages):
            passage = passage + "\n" + passages[i + 1]
            i += 1

        chunks.append(passage)
        i += 1

    if not chunks:
        raise RuntimeError("La base de connaissances Senelec est vide.")

    # 2. Créer les embeddings et l'index FAISS
    model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    embeddings = np.asarray(model.encode(chunks), dtype="float32")
    faiss.normalize_L2(embeddings)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    # 3. Récupérer la clé Groq depuis les Secrets Streamlit ou l'environnement
    try:
        api_key = st.secrets.get("GROQ_API_KEY")
    except Exception:
        api_key = None

    api_key = api_key or os.environ.get("GROQ_API_KEY")

    if not api_key:
        raise RuntimeError(
            "La clé GROQ_API_KEY n'est pas configurée dans les Secrets de Streamlit."
        )

    # 4. Initialiser le modèle de génération
    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0,
        api_key=api_key,
    )

    return model, index, chunks, llm


def recherche_hybride(question, model, index, chunks, k=5):
    mots_question = question.lower().replace("?", "").split()
    mots_etendus = set(mots_question)

    for mot in mots_question:
        if mot in SYNONYMES:
            mots_etendus.update(SYNONYMES[mot])

    scores = {}

    # Recherche par mots-clés
    for i, passage in enumerate(chunks):
        texte = passage.lower()
        score = sum(
            mot in texte
            for mot in mots_etendus
            if len(mot) > 3
        )
        if score > 0:
            scores[i] = score

    # Recherche vectorielle
    question_embedding = np.asarray(
        model.encode([question]),
        dtype="float32",
    )
    faiss.normalize_L2(question_embedding)

    distances, indices = index.search(question_embedding, len(chunks))

    for indice, distance in zip(indices[0], distances[0]):
        if indice != -1:
            scores[indice] = scores.get(indice, 0) + 0.2 * float(distance)

    resultats = sorted(
        scores.items(),
        key=lambda x: x[1],
        reverse=True,
    )

    return [
        (chunks[indice], score)
        for indice, score in resultats[:k]
    ]


def poser_question(question, model, index, chunks, llm):
    resultats = recherche_hybride(
        question,
        model,
        index,
        chunks,
        k=5,
    )

    contexte = "\n\n".join(
        passage for passage, score in resultats
    )

    prompt = f"""
Tu es Papi, un assistant client de Senelec.
Réponds en français, de manière claire, simple et précise.
Utilise uniquement les informations du contexte.
N'invente aucune information.
Si le contexte ne contient pas la réponse, indique exactement :
"Je ne dispose pas de cette information."
Donne les étapes dans l'ordre lorsqu'il s'agit d'une procédure.

CONTEXTE :
{contexte}

QUESTION :
{question}

RÉPONSE :
"""

    return llm.invoke(prompt).content


# Interface Streamlit
st.title("👨🏾‍💻 Papi, votre assistant client Senelec")
st.caption(
    "Bonjour ! Je suis Papi. Comment puis-je vous aider concernant les services Senelec ?"
)

st.sidebar.title("👨🏾‍💻 Papi")
st.sidebar.markdown("""
### Votre assistant client Senelec

Bonjour ! Je suis Papi, votre assistant virtuel.

Je peux vous aider concernant :
- Les compteurs Woyofal
- Les recharges et les tokens
- Les services Senelec
- Les demandes de branchement
- Les informations destinées aux clients

Posez-moi vos questions !
""")

if "messages" not in st.session_state:
    st.session_state.messages = []

if st.sidebar.button("🗑️ Effacer la conversation"):
    st.session_state.messages = []
    st.rerun()

try:
    model, index, chunks, llm = initialiser_assistant()
    st.sidebar.success("Papi est prêt à répondre.")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input(
        "Posez votre question sur les services Senelec..."
    )

    if question:
        st.session_state.messages.append(
            {"role": "user", "content": question}
        )

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Papi recherche les informations..."):
                reponse = poser_question(
                    question,
                    model,
                    index,
                    chunks,
                    llm,
                )
                st.markdown(reponse)

        st.session_state.messages.append(
            {"role": "assistant", "content": reponse}
        )

except Exception as e:
    st.error(f"Une erreur est survenue : {e}")
