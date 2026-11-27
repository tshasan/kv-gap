#!/usr/bin/env python3
"""Zero-dependency CLI to search Mathlib lemmas (Loogle) and prior art (arXiv, Semantic Scholar)."""

import argparse
import json
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET


def fetch_text(url: str, timeout: int = 20) -> str:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "kv-gap-prover-scout/1.0 (https://github.com)"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def cmd_loogle(query: str, limit: int) -> None:
    url = "https://loogle.lean-lang.org/json?q=" + urllib.parse.quote(query)
    data = json.loads(fetch_text(url))
    if "error" in data:
        print(f"Loogle error: {data['error']}", file=sys.stderr)
        sys.exit(1)
    hits = data.get("hits", [])
    print(f"Loogle hits: {len(hits)} (showing up to {limit})\n")
    for h in hits[:limit]:
        name = h.get("name", "?")
        typ = " ".join(h.get("type", "").split())
        mod = h.get("module", "?")
        print(f"- {name}  [{mod}]")
        print(f"  : {typ}")


def cmd_arxiv(query: str, limit: int) -> None:
    params = urllib.parse.urlencode(
        {
            "search_query": query,
            "start": 0,
            "max_results": limit,
            "sortBy": "relevance",
        }
    )
    url = f"https://export.arxiv.org/api/query?{params}"
    root = ET.fromstring(fetch_text(url))
    ns = {"a": "http://www.w3.org/2005/Atom"}
    entries = root.findall("a:entry", ns)
    print(f"arXiv results: {len(entries)}\n")
    for e in entries:
        aid = e.findtext("a:id", "", ns).strip()
        title = " ".join(e.findtext("a:title", "", ns).split())
        published = e.findtext("a:published", "", ns)[:10]
        summary = " ".join(e.findtext("a:summary", "", ns).split())
        if len(summary) > 350:
            summary = summary[:347] + "..."
        print(f"- [{published}] {title}")
        print(f"  URL: {aid}")
        print(f"  Abstract: {summary}\n")


def cmd_s2(query: str, limit: int) -> None:
    params = urllib.parse.urlencode(
        {
            "query": query,
            "limit": limit,
            "fields": "title,year,citationCount,url,abstract",
        }
    )
    url = f"https://api.semanticscholar.org/graph/v1/paper/search?{params}"
    data = json.loads(fetch_text(url))
    papers = data.get("data", [])
    print(f"Semantic Scholar results: {len(papers)}\n")
    for p in papers:
        title = p.get("title", "?")
        year = p.get("year", "?")
        cites = p.get("citationCount", 0)
        purl = p.get("url", "")
        abstract = " ".join((p.get("abstract") or "").split())
        if len(abstract) > 300:
            abstract = abstract[:297] + "..."
        print(f"- [{year} | {cites} cites] {title}")
        print(f"  URL: {purl}")
        if abstract:
            print(f"  Abstract: {abstract}")
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Search Mathlib (Loogle) and literature (arXiv, S2).")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_loogle = sub.add_parser("loogle", help="Search Mathlib lemmas via loogle.lean-lang.org")
    p_loogle.add_argument("query", help="Loogle query (e.g. 'Real.tanh', 'Finset.sum, abs')")
    p_loogle.add_argument("-n", "--limit", type=int, default=10)

    p_arxiv = sub.add_parser("arxiv", help="Search arXiv papers and abstracts")
    p_arxiv.add_argument("query", help="arXiv query (e.g. 'all:\"KV cache\" AND all:merging')")
    p_arxiv.add_argument("-n", "--limit", type=int, default=6)

    p_s2 = sub.add_parser("s2", help="Search Semantic Scholar papers with citation counts")
    p_s2.add_argument("query", help="Plain-text search query")
    p_s2.add_argument("-n", "--limit", type=int, default=6)

    args = parser.parse_args()
    if args.cmd == "loogle":
        cmd_loogle(args.query, args.limit)
    elif args.cmd == "arxiv":
        cmd_arxiv(args.query, args.limit)
    elif args.cmd == "s2":
        cmd_s2(args.query, args.limit)


if __name__ == "__main__":
    main()
