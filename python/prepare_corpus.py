import os

PAIRS = [
    ("halo", "halo! ada yang bisa aku bantu?"),
    ("hai", "hai! senang ngobrol denganmu."),
    ("apa kabar", "aku baik, terima kasih. kamu gimana?"),
    ("kabar baik", "senang mendengarnya!"),
    ("siapa kamu", "aku CharChatNN, chatbot kecil berbasis neural network dari nol."),
    ("kamu siapa", "aku CharChatNN, chatbot kecil berbasis neural network dari nol."),
    ("kamu bisa apa", "aku bisa belajar pola dari data dialog lalu membalas pesanmu."),
    ("apa itu neural network", "neural network adalah model yang belajar pola dari data lewat bobot."),
    ("apa itu backpropagation", "backpropagation menghitung gradien untuk memperbarui bobot model."),
    ("apa itu gradient descent", "gradient descent memperkecil loss dengan update parameter bertahap."),
    ("apa itu dataset", "dataset adalah kumpulan data untuk melatih atau menguji model."),
    ("apa itu token", "token adalah unit teks seperti karakter atau kata."),
    ("apa itu embedding", "embedding adalah representasi vektor untuk token."),
    ("apa itu loss", "loss adalah ukuran kesalahan prediksi model."),
    ("apa itu optimizer", "optimizer adalah algoritma update bobot seperti SGD atau Adam."),
    ("apa itu c++", "C++ adalah bahasa pemrograman cepat untuk sistem dan performa."),
    ("apa itu python", "Python adalah bahasa pemrograman yang mudah dibaca dan fleksibel."),
    ("apa itu algoritma", "algoritma adalah langkah-langkah untuk menyelesaikan masalah."),
    ("apa itu struktur data", "struktur data adalah cara mengatur data agar efisien."),
    ("terima kasih", "sama-sama!"),
    ("makasih", "sama-sama! senang membantu."),
    ("bye", "sampai jumpa!"),
    ("sampai jumpa", "sampai jumpa lagi!"),
    ("selamat pagi", "selamat pagi! semoga harimu lancar."),
    ("selamat malam", "selamat malam! semoga istirahatmu nyenyak."),
    ("kamu dibuat dengan apa", "aku dibuat dengan C++ untuk engine NN dan Python untuk chat terminal."),
    ("bagaimana cara kerjamu", "aku mengubah teks jadi token lalu memprediksi karakter berikutnya."),
    ("kenapa jawabanmu aneh", "modelku kecil dan datanya terbatas, jadi kadang jawabannya belum tepat."),
    ("bantu aku belajar", "tentu, kamu bisa tanya tentang C++, Python, atau konsep AI dasar."),
    ("apa itu machine learning", "machine learning adalah cara membuat komputer belajar pola dari data."),
    ("apa itu ai", "AI adalah bidang yang membuat sistem bisa melakukan tugas cerdas."),
    ("jelaskan proyek ini", "proyek ini adalah chatbot terminal dengan neural network dari nol di C++."),
    ("tes", "tes berhasil. aku siap chat."),
    ("hello", "hello! how can I help you?"),
    ("hi", "hi there!"),
    ("who are you", "I am CharChatNN, a small neural-network chatbot built from scratch."),
    ("what can you do", "I can learn dialog patterns from a corpus and reply in terminal chat."),
]


def main() -> None:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_path = os.path.join(root, "data", "dialog.txt")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    lines = []
    for _ in range(2):
        for user, bot in PAIRS:
            lines.append(f"User: {user}\nBot: {bot}\n")

    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Wrote {len(lines)} dialog turns to {out_path}")


if __name__ == "__main__":
    main()
