<h1 align="center">💬 Product Evaluation using Comment Analysis</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white" />
  <img src="https://img.shields.io/badge/NLTK-154F5B?style=flat-square" />
  <img src="https://img.shields.io/badge/Model-GCN%20%7C%20RNN-8A2BE2?style=flat-square" />
</p>

> Sentiment-based product evaluation from customer reviews, comparing a **Graph Convolutional Network** with a recurrent neural network baseline.

## 📖 Overview

Customer comments say a lot about product quality. This project classifies review sentiment with two deep-learning approaches:

| Model | Idea |
|---|---|
| **GCN** (`Model_GCN/`) | Builds a heterogeneous **word–comment graph** and learns node representations with graph convolutions (Text-GCN style) |
| **RNN** (`Model_RNN.ipynb`) | `TextVectorization` → Embedding → recurrent layers → softmax classifier, using `tf.data` pipelines |

## 📂 Structure

```
Model_GCN/
├── data_preprocessing.py         # cleaning, stop-word removal (NLTK)
├── create_comment_word_graph.py  # builds the word–comment graph
├── layers.py, models.py, inits.py
├── metrics.py, utils.py
└── train.py                      # training entry point
Model_RNN.ipynb                   # RNN baseline (Colab notebook)
```

## 🚀 Run

```bash
# GCN
cd Model_GCN
python data_preprocessing.py
python create_comment_word_graph.py
python train.py

# RNN: open Model_RNN.ipynb in Jupyter or Google Colab
```

## 👤 Author

**Mudasir Syed** · [GitHub](https://github.com/Syedmudasar)
