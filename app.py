"""Run from the project folder with python -m streamlit run app.py."""
import json
import re
from pathlib import Path

import numpy as np
import streamlit as st
from tensorflow import keras

st.set_page_config(page_title="Next word prediction", page_icon="📖")
st.title("What comes next?")
st.caption("An LSTM trained on Alice’s Adventures in Wonderland")

folder = Path(__file__).resolve().parent / "artifacts"
model_path = folder / "next_word_model.keras"
config_path = folder / "vocabulary.json"
if not (model_path.exists() and config_path.exists()):
    st.info("Run notebooks/experiments.ipynb through section 10, then refresh.")
    st.stop()


@st.cache_resource
def load_resources(model_time, vocab_time):
    # File timestamps invalidate the cache after retraining.
    model = keras.models.load_model(model_path, compile=False)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    return model, config["vocab"], config["width"]


model, vocab, width = load_resources(model_path.stat().st_mtime_ns,
                                     config_path.stat().st_mtime_ns)
ids = {word: i for i, word in enumerate(vocab)}
if model.input_shape[1] != width or model.output_shape[-1] != len(vocab):
    st.error("The model and vocabulary do not match. Finish section 10 and refresh.")
    st.stop()


def tokenize(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)*", text.lower().replace("’", "'"))


def predict(tokens):
    x = np.array([[ids.get(w, 0) for w in tokens[-width:]]], dtype="int32")
    scores = model(x, training=False).numpy()[0]
    best = np.argsort(-scores[1:])[:10] + 1
    return [vocab[i] for i in best], scores[best]


def generate(tokens, count, temperature):
    context = tokens.copy()
    rng = np.random.default_rng()
    for _ in range(count):
        words, probs = predict(context)
        if temperature == 0:
            choice = words[0]
        else:
            logits = np.log(np.maximum(probs, 1e-12)) / temperature
            weights = np.exp(logits - logits.max())
            choice = rng.choice(words, p=weights / weights.sum())
        context.append(choice)
    return " ".join(context[len(tokens):])


with st.form("prediction"):
    prompt = st.text_area(f"Enter at least {width} words",
                          "Alice was beginning to get very tired of")
    temp = st.slider("Temperature", 0.0, 2.0, 0.8, 0.1,
                     help="Zero always chooses the first suggestion.")
    length = st.slider("Words to generate", 5, 50, 15)
    submit = st.form_submit_button("Predict and generate", type="primary")

if submit:
    tokens = tokenize(prompt)
    if len(tokens) < width:
        st.warning(f"Please add {width-len(tokens)} more words.")
        st.stop()
    st.caption("Context used • " + " ".join(tokens[-width:]))
    unknown = sorted(set(tokens[-width:]).difference(ids))
    if unknown:
        st.warning("Unseen words mapped to ID 0 — " + ", ".join(unknown))
    st.subheader("Five likely next words")
    words, probs = predict(tokens)
    for word, p in zip(words[:5], probs[:5]):
        st.progress(float(p), text=f"{word}  ·  {p:.2%}")
    st.subheader("One possible continuation")
    st.write(prompt.strip() + " " + generate(tokens, length, temp))
    st.caption("This small model may repeat phrases or produce unusual grammar.")
