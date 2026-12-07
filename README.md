# CharChatNN

Eksperimen chatbot terminal berbasis **neural network dari nol** (C++17) dengan frontend chat Python.

> Catatan: ini bukan LLM. Modelnya kecil (character-level neural language model) yang dilatih dari corpus contoh, tetapi pipeline NN (math, forward/backward, training, inference) dibuat dari nol.

## Arsitektur
- **C++ (`src/`)**: engine NN dari nol (matrix ops, backprop, optimizer, tokenizer, training, inference, save/load model)
- **Python (`python/chat.py`)**: terminal chat UI yang berkomunikasi dengan engine C++ via subprocess (stdin/stdout protocol)

## Build (g++)
```bash
g++ -std=c++17 -O2 -Wall -Wextra -pedantic -I src src/main.cpp -o charchatnn
```

## Rencana Fitur
- Training model dari corpus dialog
- Generate balasan berbasis konteks input
- Mode chat interaktif di terminal (Python)
- Save/load bobot model

## Status
Sedang dibangun secara bertahap.
