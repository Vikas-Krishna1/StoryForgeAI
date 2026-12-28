
from pathlib import Path
from urllib.request import Request, urlopen
import time

OUTPUT_DIR = Path("storytelling_data/raw")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Project Gutenberg plain-text UTF-8 editions.
BOOKS = {
    "twenty_thousand_leagues.txt":
        "https://www.gutenberg.org/cache/epub/164/pg164.txt",

    "journey_to_center_of_earth.txt":
        "https://www.gutenberg.org/cache/epub/18857/pg18857.txt",

    "time_machine.txt":
        "https://www.gutenberg.org/cache/epub/35/pg35.txt",

    "sherlock_holmes.txt":
        "https://www.gutenberg.org/cache/epub/1661/pg1661.txt",

    "alice_in_wonderland.txt":
        "https://www.gutenberg.org/cache/epub/11/pg11.txt",
}



def download_book(filename, url):
    output_path = OUTPUT_DIR / filename

    if output_path.exists():
        print(f"Already downloaded: {filename}")
        return

    request = Request(
        url,
        headers={"User-Agent": "StoryForgeAI/1.0"},
    )

    for attempt in range(1, 4):
        try:
            print(f"Downloading {filename} (attempt {attempt}/3)...")

            with urlopen(request, timeout=90) as response:
                content = response.read()

            text = content.decode("utf-8-sig")

            if len(text.strip()) < 1000:
                raise ValueError("Downloaded file is unexpectedly small.")

            output_path.write_text(text, encoding="utf-8")

            print(
                f"Downloaded: {filename} "
                f"({len(text):,} characters)"
            )
            return

        except Exception as error:
            print(f"Attempt {attempt} failed: {error}")

            if attempt < 3:
                time.sleep(5)

    print(f"Giving up on: {filename}")



def main():
    print("StoryForgeAI Fiction Downloader")
    print("=" * 40)

    for filename, url in BOOKS.items():
        download_book(filename, url)
        time.sleep(2)

    print("\nDownload process complete.")

    print("\nFiles:")
    for path in sorted(OUTPUT_DIR.glob("*.txt")):
        print(f"{path.name}: {path.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
