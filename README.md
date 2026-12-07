# experiment CharChatNN by BigPickle

Proyek **chatbot terminal** berbasis **neural network dari nol** (from scratch) dengan:
- **C++17** sebagai engine NN (math, training, inference, save/load model)
- **Python** sebagai antarmuka chat terminal (subprocess protocol ke engine C++)

> Catatan: ini bukan LLM besar. Modelnya kecil (character-level neural language model) yang dilatih dari corpus dialog. Tujuan proyek ini adalah implementasi end-to-end NN dari nol yang bisa dipakai chat di terminal.

## Fitur
- Implementasi matrix/vector math dasar dari nol (`src/math_util.hpp`)
- Tokenizer byte-level (`src/tokenizer.hpp`)
- Dataset pipeline dari corpus teks (`src/dataset.hpp`)
- Neural language model char-level (embedding + MLP + softmax) (`src/model.hpp`)
- Backpropagation manual + optimizer SGD (Adam juga tersedia di kode)
- Save/load model biner
- CLI engine C++: `train`, `generate`, `chat-protocol`, `info`
- Python terminal chat (`python/chat.py`) yang ngobrol dengan engine C++ via stdin/stdout
- Script generator corpus contoh (`python/prepare_corpus.py`)

## Struktur
- `src/main.cpp` - CLI engine
- `src/math_util.hpp` - operasi matrix/vector
- `src/tokenizer.hpp` - tokenizer byte-level
- `src/dataset.hpp` - loader corpus & builder sample
- `src/model.hpp` - model NN, forward/backward, sampling, save/load
- `python/chat.py` - UI chat terminal (Python)
- `python/prepare_corpus.py` - generate corpus dialog contoh
- `data/dialog.txt` - corpus dialog contoh

## Build (g++)
```bash
g++ -std=c++17 -O2 -Wall -Wextra -pedantic -I src src/main.cpp -o charchatnn.exe
```

## 1) Siapkan corpus (opsional, sudah ada contoh)
```bash
python python/prepare_corpus.py
```

## 2) Latih model
```bash
.\charchatnn.exe train --data data/dialog.txt --out model.bin --epochs 6 --lr 0.02 --ctx 48 --emb 24 --h1 96 --h2 96
```

Contoh parameter:
- `--ctx` panjang konteks karakter
- `--emb` dimensi embedding
- `--h1`, `--h2` ukuran hidden layer
- `--lr` learning rate
- `--epochs` jumlah epoch

Tips: untuk model kecil, jalankan training beberapa kali (resume otomatis jika `model.bin` sudah ada) sampai balasan lebih stabil.

## 3) Chat di terminal (Python + C++ engine)
```bash
python python/chat.py --model model.bin --temp 0.2 --topk 5 --max-tokens 120
```

Perintah di dalam chat:
- `/help` bantuan
- `/info` info sesi
- `/quit` keluar

## 4) Generate langsung dari engine C++
```bash
.\charchatnn.exe generate --model model.bin --prompt "User: halo`nBot: " --max 120 --temp 0.2 --topk 5
```

## Cara kerja singkat
1. Teks corpus diubah menjadi token byte.
2. Model dilatih memprediksi karakter berikutnya dari konteks sebelumnya.
3. Saat chat, prompt `User: ...\nBot: ` diberi ke model.
4. Model menghasilkan balasan karakter demi karakter (sampling).
5. Python menampilkan balasan di terminal.

## Catatan
- Kualitas balasan sangat bergantung pada ukuran corpus, arsitektur, dan lama training.
- Proyek ini fokus pada implementasi konsep NN/CS dari nol (bukan kualitas chatbot produksi).
