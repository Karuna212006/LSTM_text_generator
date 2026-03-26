# LSTM Text Generation Project

This project trains an LSTM-based text generator on Project Gutenberg text (Alice in Wonderland) and generates new sentences from seed prompts.

## Setup

1. Create a Python virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run training and generation

```bash
python train_text_generator.py
```

## Notes
- This implementation downloads text from `https://www.gutenberg.org/files/11/11-0.txt`. Use a local file path or a different URL if needed.
- Training can take some time, especially without GPU.
- Generated model is saved to `model/lstm_text_generator.keras`.

