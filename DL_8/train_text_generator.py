import re
import os
import numpy as np
import requests
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dropout, Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping


def download_text(url: str, max_chars: int = None) -> str:
    print(f"Downloading text from: {url}")
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    text = response.text
    if max_chars is not None and len(text) > max_chars:
        text = text[:max_chars]
    return text.lower()


def split_into_sentences(text: str) -> list[str]:
    # Keep punctuation delimiters and drop empty sentences.
    text = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 0]
    return sentences


def build_sequences(sentences: list[str], tokenizer: Tokenizer, min_len: int = 3) -> list[list[int]]:
    sequences = []
    for sentence in sentences:
        token_list = tokenizer.texts_to_sequences([sentence])[0]
        if len(token_list) < min_len + 1:
            continue
        for i in range(min_len, len(token_list)):
            sequences.append(token_list[: i + 1])

    if len(sequences) == 0:
        raise ValueError("Not enough sequence data after tokenization; reduce min_len or provide more text")
    return sequences


def sample_probabilities(predictions: np.ndarray, temperature: float = 0.8) -> int:
    predictions = np.asarray(predictions).astype("float64")
    predictions = np.log(predictions + 1e-8) / temperature
    exp_preds = np.exp(predictions)
    predictions = exp_preds / np.sum(exp_preds)
    return np.random.choice(len(predictions), p=predictions)


def generate_text(seed_text: str, model, tokenizer: Tokenizer, max_sequence_len: int, num_words: int = 25, temperature: float = 0.8) -> str:
    output = seed_text
    for _ in range(num_words):
        token_list = tokenizer.texts_to_sequences([output])[0]
        token_list = pad_sequences([token_list], maxlen=max_sequence_len - 1, padding="pre")
        preds = model.predict(token_list, verbose=0)[0]
        next_index = sample_probabilities(preds, temperature)
        next_word = tokenizer.index_word.get(next_index, "")
        if next_word == "" or next_word == "<UNK>":
            break
        output += " " + next_word
    return output


def main() -> None:
    data_url = "https://www.gutenberg.org/files/11/11-0.txt"
    max_text_chars = 2_500_000
    vocab_size = 5000
    max_seq_len = 30

    raw_text = download_text(data_url, max_chars=max_text_chars)
    print("Downloaded text length", len(raw_text))

    sentences = split_into_sentences(raw_text)
    print("Sentence count", len(sentences))

    tokenizer = Tokenizer(num_words=vocab_size, oov_token="<UNK>")
    tokenizer.fit_on_texts(sentences)
    print("Vocabulary size (seen)", len(tokenizer.word_index))

    sequences = build_sequences(sentences, tokenizer, min_len=3)
    print("Total sequences", len(sequences))

    max_length = min(max_seq_len, max(len(seq) for seq in sequences))
    sequences = pad_sequences(sequences, maxlen=max_length, padding="pre")

    sequences = np.array(sequences)
    X = sequences[:, :-1]
    y = sequences[:, -1]

    y = tf.keras.utils.to_categorical(y, num_classes=vocab_size)

    model = Sequential(
        [
            Embedding(vocab_size, 128, input_length=max_length - 1),
            LSTM(256, return_sequences=True),
            Dropout(0.3),
            LSTM(256),
            Dense(vocab_size, activation="softmax"),
        ]
    )

    model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    model.summary()

    early_stop = EarlyStopping(monitor="loss", patience=2, restore_best_weights=True)

    model.fit(
        X,
        y,
        epochs=20,
        batch_size=128,
        verbose=1,
        callbacks=[early_stop],
    )

    os.makedirs("model", exist_ok=True)
    model_path = os.path.join("model", "lstm_text_generator.keras")
    model.save(model_path)
    print(f"Model saved to {model_path}")

    seeds = [
        ("Alice was", 0.7),
        ("the rabbit", 0.9),
        ("she said", 1.0),
    ]

    print("\nTEXT GENERATION OUTPUT\n")
    for seed, temp in seeds:
        out = generate_text(seed.lower(), model, tokenizer, max_length, num_words=30, temperature=temp)
        print(f"Seed: {seed}")
        print(f"Temperature: {temp}")
        print(f"Generated: {out}\n")


if __name__ == "__main__":
    main()
