# Next Word Prediction Using LSTM

An end-to-end Natural Language Processing project
that predicts the next word in a sequence and
generates text using Long Short-Term Memory
neural networks.

## Problem Statement

The objective is to build a language model that
learns sequential dependencies from textual data
and predicts the most probable next word given
the previous eight words.

## Features

- Automated dataset downloading
- Text preprocessing and tokenization
- Vocabulary creation
- Sliding window sequence generation
- Trainable word embeddings
- LSTM-based language modelling
- Top-1 and Top-5 evaluation
- Greedy text generation
- Temperature-based sampling
- Interactive Streamlit application

## Dataset

Alice's Adventures in Wonderland by Lewis Carroll.

Source:
https://www.gutenberg.org/ebooks/11

## Technology Stack

- Python
- TensorFlow
- Keras
- NumPy
- Matplotlib
- Streamlit
- Jupyter Notebook

## Model Architecture

| Layer | Configuration |
|---|---|
| Input | 8 tokens |
| Embedding | 64 dimensions |
| LSTM | 128 units |
| Dropout | 0.2 |
| Dense | Vocabulary size |
| Output activation | Softmax |

## Training Configuration

- Optimizer: Adam
- Learning rate: 0.001
- Loss: Sparse Categorical Cross-Entropy
- Batch size: 128
- Maximum epochs: 15
- Early stopping patience: 3

## Installation

Clone the repository and navigate to its directory.

Create a Conda environment.

```bash
conda create -n nextword python=3.12 pip -y
conda activate nextword
```

Install dependencies.

```bash
python -m pip install -r requirements.txt
```

## Model Training

Open notebooks/experiments.ipynb and execute
all cells in order.

The notebook downloads the dataset and generates
the trained model and vocabulary inside artifacts/.

## Run the Application

```bash
python -m streamlit run app.py
```

## Evaluation

The model is evaluated using:

- Cross-entropy loss
- Top-1 accuracy
- Top-5 accuracy
- Perplexity
- Most frequent word baseline
- Vocabulary coverage

## Limitations

- Limited training corpus
- Fixed context length
- Word-level unknown token handling
- Repetitive text generation
- Limited generalization to unrelated domains

## Future Improvements

- Training on larger datasets
- Subword tokenization using BPE
- GRU and stacked LSTM comparison
- Attention mechanisms
- Transformer-based language modelling

## Author

Mohammad Sabhauddin
