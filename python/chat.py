import argparse
import os
import subprocess
import sys
from typing import List


def find_engine(root: str, engine_arg: str | None) -> str:
    if engine_arg:
        return engine_arg
    candidates = [
        os.path.join(root, "charchatnn.exe"),
        os.path.join(root, "charchatnn"),
        os.path.join(root, "build", "charchatnn.exe"),
        os.path.join(root, "build", "charchatnn"),
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    return candidates[0]


def start_engine(engine: str, model: str, data: str, temp: float, topk: int, max_tokens: int) -> subprocess.Popen:
    cmd: List[str] = [
        engine,
        "chat-protocol",
        "--model",
        model,
        "--data",
        data,
        "--temp",
        str(temp),
        "--topk",
        str(topk),
        "--max",
        str(max_tokens),
    ]
    return subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )


def read_until_ready(proc: subprocess.Popen) -> None:
    assert proc.stdout is not None
    while True:
        line = proc.stdout.readline()
        if line == "":
            err = ""
            if proc.stderr is not None:
                err = proc.stderr.read()
            raise RuntimeError("Engine exited before READY.\n" + err)
        line = line.rstrip("\r\n")
        if line == "READY":
            return
        # Print any startup logs
        if line.strip():
            print(f"[engine] {line}")


def send_input(proc: subprocess.Popen, text: str) -> str:
    assert proc.stdin is not None
    assert proc.stdout is not None
    proc.stdin.write("INPUT " + text.replace("\n", " ") + "\n")
    proc.stdin.flush()

    while True:
        line = proc.stdout.readline()
        if line == "":
            err = ""
            if proc.stderr is not None:
                err = proc.stderr.read()
            raise RuntimeError("Engine closed connection.\n" + err)
        line = line.rstrip("\r\n")
        if line.startswith("REPLY "):
            return line[len("REPLY "):]
        if line.startswith("[") or line.startswith("INFO") or line.startswith("WARN"):
            print(f"[engine] {line}")
        # ignore other lines


def print_help() -> None:
    print("Commands:")
    print("  /help           tampilkan bantuan")
    print("  /quit           keluar")
    print("  /temp <nilai>   ubah temperature (contoh: /temp 0.7)")
    print("  /topk <nilai>   info: top-k di-set saat engine start (restart untuk ubah)")
    print("  /info           info session")


def main() -> int:
    parser = argparse.ArgumentParser(description="Terminal chat UI untuk CharChatNN (C++ engine)")
    parser.add_argument("--engine", default=None, help="Path ke binary charchatnn(.exe)")
    parser.add_argument("--model", default="model.bin", help="Path model .bin")
    parser.add_argument("--data", default="data/dialog.txt", help="Path corpus dialog (untuk neural scoring reply)")
    parser.add_argument("--temp", type=float, default=0.2, help="Temperature sampling")
    parser.add_argument("--topk", type=int, default=5, help="Top-k sampling")
    parser.add_argument("--max-tokens", type=int, default=120, help="Maks token/char yang digenerate")
    args = parser.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    engine = find_engine(root, args.engine)
    model = args.model
    if not os.path.isabs(model):
        model = os.path.join(root, model)
    data = args.data
    if not os.path.isabs(data):
        data = os.path.join(root, data)

    if not os.path.isfile(engine):
        print(f"Engine tidak ditemukan: {engine}")
        print("Build dulu dengan: g++ -std=c++17 -O2 -Wall -Wextra -pedantic -I src src/main.cpp -o charchatnn.exe")
        return 1
    if not os.path.isfile(model):
        print(f"Model tidak ditemukan: {model}")
        print("Latih dulu model, contoh:")
        print("  .\\charchatnn.exe train --data data/dialog.txt --out model.bin --epochs 6 --lr 0.02 --ctx 48 --emb 24 --h1 96 --h2 96")
        return 1

    print("CharChatNN - terminal chat")
    print("--------------------------")
    print(f"engine : {engine}")
    print(f"model  : {model}")
    print(f"temp   : {args.temp} | topk={args.topk} | max_tokens={args.max_tokens}")
    print("Ketik pesan untuk chat. Gunakan /help untuk perintah.\n")

    proc = start_engine(engine, model, data, args.temp, args.topk, args.max_tokens)
    try:
        read_until_ready(proc)
    except Exception as e:
        print(str(e))
        return 1

    temp = args.temp
    try:
        while True:
            try:
                user = input("you> ").strip()
            except EOFError:
                print()
                break
            except KeyboardInterrupt:
                print()
                break

            if not user:
                continue

            if user.lower() in {"/quit", "/exit"}:
                break
            if user.lower() == "/help":
                print_help()
                continue
            if user.lower() == "/info":
                print(f"model={model} temp={temp} topk={args.topk} max_tokens={args.max_tokens}")
                continue
            if user.lower().startswith("/temp "):
                try:
                    temp = float(user.split(None, 1)[1])
                    print(f"(temperature dicatat: {temp}. Restart chat.py untuk menerapkannya ke engine)")
                except Exception:
                    print("Format: /temp 0.7")
                continue

            try:
                reply = send_input(proc, user)
            except Exception as e:
                print(f"[error] {e}")
                break

            # decode escaped newlines from engine protocol
            reply = reply.replace("\\n", "\n").strip()
            print(f"bot> {reply}")

    finally:
        try:
            if proc.stdin:
                proc.stdin.write("__QUIT__\n")
                proc.stdin.flush()
        except Exception:
            pass
        try:
            proc.terminate()
        except Exception:
            pass

    print("Bye.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
