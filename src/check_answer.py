from src.store import HubStore
from src.answer import answer

QUESTIONS = [
    "how do transformer models use attention?",
    "what is the main security control family in NIST 800-53?",
    "what is the capital of France?",
]


def main():
    store = HubStore()
    for q in QUESTIONS:
        print("=" * 70)
        print("QUESTION:", q)
        text, prompt, chunks = answer(store, q, n=5)
        print(f"chunks used: {len(chunks)} | prompt chars: {len(prompt)}")
        for c in chunks:
            line = f"   {c['metadata']['source']} p{c['metadata']['page']}"
            if c.get("twins"):
                line += "  also in: " + "; ".join(f"{s} p{p}" for s, p in c["twins"])
            print(line)
        print("\nANSWER:\n" + text)


if __name__ == "__main__":
    main()
