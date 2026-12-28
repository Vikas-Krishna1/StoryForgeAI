
from pathlib import Path

RAW_DIR = Path("storytelling_data/raw")

for path in sorted(RAW_DIR.glob("*.txt")):
    text = path.read_text(encoding="utf-8")

    print("\n" + "=" * 70)
    print(f"FILE: {path.name}")
    print("=" * 70)

    print("\nFIRST 700 CHARACTERS:")
    print(repr(text[:700]))

    print("\nLAST 700 CHARACTERS:")
    print(repr(text[-700:]))

    print("\nGUTENBERG MARKER CHECK:")

    markers = [
        "*** START OF",
        "*** END OF",
        "START OF THE PROJECT GUTENBERG",
        "END OF THE PROJECT GUTENBERG",
    ]

    for marker in markers:
        print(f"{marker}: {text.find(marker)}")
