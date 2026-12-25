"""Download Project Gutenberg War & Peace into carbonbrain/data/war_and_peace.txt."""

import os
import urllib.request

URL = "https://www.gutenberg.org/cache/epub/2600/pg2600.txt"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "war_and_peace.txt")


def main() -> None:
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    if os.path.exists(OUT):
        print(f"Already exists: {OUT} ({os.path.getsize(OUT):,} bytes)")
        return
    print(f"Downloading {URL} -> {OUT} ...")
    urllib.request.urlretrieve(URL, OUT)
    print(f"Done ({os.path.getsize(OUT):,} bytes)")


if __name__ == "__main__":
    main()
