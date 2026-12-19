"""
Download the corpus listed in corpus_manifest.json into data/raw/.

    python -m phase2_rag.download_corpus

If a site blocks the request, open the URL in a browser, save the page (HTML or PDF)
as data/raw/<slug>.html / <slug>.pdf, and re-run: existing files are skipped.
"""
import json
import time

import requests

from .config import MANIFEST, RAW_DIR

HEADERS = {"User-Agent": "Mozilla/5.0 (DS462 student project; educational use)"}


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text())
    ok, failed = 0, []
    for d in manifest["documents"]:
        if "url" not in d:
            continue
        path = RAW_DIR / f"{d['slug']}.{d['type']}"
        if path.exists() and path.stat().st_size > 1000:
            ok += 1
            continue
        try:
            r = requests.get(d["url"], headers=HEADERS, timeout=30)
            r.raise_for_status()
            path.write_bytes(r.content)
            ok += 1
            print(f"[ok]   Doc{d['doc_num']:<3} {d['slug']}  ({len(r.content)//1024} KB)")
            time.sleep(1.0)  # be polite
        except Exception as e:  # noqa: BLE001
            tag = "skip" if d.get("optional") else "FAIL"
            failed.append(d["slug"])
            print(f"[{tag}] Doc{d['doc_num']:<3} {d['slug']}: {e}")
    print(f"\n{ok} documents available in {RAW_DIR}; {len(failed)} failed: {failed}")


if __name__ == "__main__":
    main()
