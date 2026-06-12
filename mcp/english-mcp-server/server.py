#!/usr/bin/env python3
"""
English Learning MCP Server

Provides three tools for the NCE English Learning companion:
  - dictionary_lookup: word definitions, phonetics, examples
  - web_search:       DuckDuckGo web search
  - tts_generate:     edge-tts speech synthesis
"""

from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

import httpx
from duckduckgo_search import DDGS
import mcp.server.stdio
from mcp.server import Server
from mcp.server.models import InitializationOptions
from mcp.types import TextContent, Tool

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger("english-mcp-server")


# ── Audio output directory ────────────────────────────────────────────
AUDIO_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "audio")
)
os.makedirs(AUDIO_DIR, exist_ok=True)


# ── Lifespan: shared httpx client + DDGS ──────────────────────────────
@asynccontextmanager
async def app_lifespan(_server: Server) -> AsyncIterator[dict[str, Any]]:
    http = httpx.AsyncClient(timeout=15.0)
    ddgs = DDGS()
    try:
        yield {"http": http, "ddgs": ddgs}
    finally:
        await http.aclose()


server = Server("english-mcp-server", lifespan=app_lifespan)


# ── Tool definitions ──────────────────────────────────────────────────
@server.list_tools()
async def handle_list_tools() -> list[Tool]:
    return [
        Tool(
            name="dictionary_lookup",
            description="Look up an English word: definitions, phonetics, part of speech, and usage examples via the Free Dictionary API",
            inputSchema={
                "type": "object",
                "properties": {
                    "word": {
                        "type": "string",
                        "description": "The word to look up",
                    }
                },
                "required": ["word"],
            },
        ),
        Tool(
            name="web_search",
            description="Search the web via DuckDuckGo. Returns titles, snippets, and URLs.",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum results (default 5)",
                    },
                },
                "required": ["query"],
            },
        ),
        Tool(
            name="tts_generate",
            description=(
                "Convert English text to speech audio via edge-tts. "
                "Saves an MP3 file under en Learning/audio/ and returns the file path."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "Text to read aloud",
                    },
                    "filename": {
                        "type": "string",
                        "description": "Output filename (e.g. lesson01.mp3)",
                    },
                },
                "required": ["text", "filename"],
            },
        ),
        Tool(
            name="anki_add_card",
            description=(
                "Push a flashcard to Anki via AnkiConnect. "
                "Creates or updates a card in the NCE English deck. "
                "Requires Anki running with AnkiConnect addon (port 8765)."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "front": {
                        "type": "string",
                        "description": "Front of the card (question / word)",
                    },
                    "back": {
                        "type": "string",
                        "description": "Back of the card (answer / definition)",
                    },
                    "deck": {
                        "type": "string",
                        "description": "Deck name (default: NCE-English)",
                    },
                    "model": {
                        "type": "string",
                        "description": "Note model: NCE-Basic (vocab) or NCE-Grammar (grammar). Default: NCE-Basic",
                    },
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of tags (e.g. ['nce2', 'L01', 'vocab'])",
                    },
                },
                "required": ["front", "back"],
            },
        ),
    ]


# ── Tool handlers ─────────────────────────────────────────────────────
@server.call_tool()
async def handle_call_tool(
    name: str, arguments: dict[str, Any] | None
) -> list[TextContent]:
    if arguments is None:
        arguments = {}

    ctx = server.request_context
    lifespan = ctx.lifespan

    if name == "dictionary_lookup":
        result = await _dictionary_lookup(lifespan["http"], arguments["word"])
    elif name == "web_search":
        result = await _web_search(
            lifespan["ddgs"],
            arguments["query"],
            arguments.get("max_results", 5),
        )
    elif name == "tts_generate":
        result = await _tts_generate(arguments["text"], arguments["filename"])
    elif name == "anki_add_card":
        result = await _anki_add_card(
            lifespan["http"],
            arguments["front"],
            arguments["back"],
            arguments.get("deck", "NCE-English::Grammar" if arguments.get("model") == "NCE-Grammar" else "NCE-English"),
            arguments.get("tags", []),
            arguments.get("model", "NCE-Basic"),
        )
    else:
        raise ValueError(f"Unknown tool: {name}")

    return [TextContent(type="text", text=result)]


# ── dictionary_lookup ─────────────────────────────────────────────────
async def _dictionary_lookup(http: httpx.AsyncClient, word: str) -> str:
    import urllib.parse
    url = f"https://api.dictionaryapi.dev/api/v2/entries/en/{urllib.parse.quote(word)}"

    try:
        resp = await http.get(url)
        resp.raise_for_status()
        data = resp.json()
    except httpx.HTTPStatusError as e:
        if e.response.status_code == 404:
            return f"Word not found: '{word}'"
        return f"Dictionary API error: {e}"
    except Exception as e:
        return f"Dictionary API error: {e}"

    if not data:
        return f"No definitions found for '{word}'"

    entry = data[0]
    lines: list[str] = []
    lines.append(f"## {entry.get('word', word)}")

    phonetics = entry.get("phonetics", [])
    texts = [p.get("text", "") for p in phonetics if p.get("text")]
    if texts:
        lines.append(f"**Phonetics:** {' / '.join(texts)}")

    for meaning in entry.get("meanings", []):
        pos = meaning.get("partOfSpeech", "")
        for i, d in enumerate(meaning.get("definitions", [])[:3], 1):
            defn = d.get("definition", "")
            example = d.get("example")
            syns = d.get("synonyms", [])[:3]
            ants = d.get("antonyms", [])[:3]
            line = f"- **{pos}** {i}. {defn}"
            if example:
                line += f'\n  > "{example}"'
            if syns:
                line += f"\n  *Synonyms:* {', '.join(syns)}"
            if ants:
                line += f"\n  *Antonyms:* {', '.join(ants)}"
            lines.append(line)

    return "\n\n".join(lines)


# ── web_search ────────────────────────────────────────────────────────
async def _web_search(ddgs: DDGS, query: str, max_results: int = 5) -> str:
    def _search() -> list[dict[str, str]]:
        results = ddgs.text(query, max_results=max_results)
        if isinstance(results, list):
            return [
                {"title": r.get("title", ""), "href": r.get("href", ""),
                 "body": r.get("body", "")}
                for r in results
            ]
        return [
            {"title": r.get("title", ""), "href": r.get("href", ""),
             "body": r.get("body", "")}
            for r in results
        ]

    try:
        results = await asyncio.wait_for(
            asyncio.to_thread(_search), timeout=15.0
        )
    except asyncio.TimeoutError:
        return f"Search timed out (query: '{query}'). The search backend may be unreachable from this network."
    except Exception as e:
        return f"Search error: {e}"

    if not results:
        return f"No results for '{query}'"

    parts = [f"Search results for '{query}':\n"]
    for i, r in enumerate(results, 1):
        parts.append(f"{i}. [{r['title']}]({r['href']})")
        parts.append(f"   {r['body'][:300]}\n")
    return "\n".join(parts).strip()


# ── anki_add_card ─────────────────────────────────────────────────────

ANKI_CONNECT_URL = "http://127.0.0.1:8765"

async def _anki_add_card(
    http: httpx.AsyncClient,
    front: str,
    back: str,
    deck: str = "NCE-English",
    tags: list[str] | None = None,
    model: str = "NCE-Basic",
) -> str:
    """Send a card to Anki via AnkiConnect."""
    import json as _json
    if tags is None:
        tags = []

    # First ensure the deck exists
    try:
        resp = await http.post(ANKI_CONNECT_URL, json={
            "action": "createDeck",
            "version": 6,
            "params": {"deck": deck},
        })
        resp.raise_for_status()
    except Exception as e:
        return f"AnkiConnect error (is Anki running?): {e}"

    # Build the note
    note = {
        "deckName": deck,
        "modelName": model,
        "fields": {
            "Front": front,
            "Back": back,
        },
        "tags": tags,
    }

    try:
        resp = await http.post(ANKI_CONNECT_URL, json={
            "action": "addNote",
            "version": 6,
            "params": {"note": note},
        })
        resp.raise_for_status()
        result = resp.json()
        if result.get("error"):
            return f"Anki error: {result['error']}"
        note_id = result.get("result")
        return (f"Card added to Anki deck {deck!r} (id: {note_id}).\n"
                f'Front: {front!r}\n'
                f'Back: {back!r}\n'
                f"Tags: {tags}")
    except Exception as e:
        return f"AnkiConnect error: {e}"

# ── tts_generate ──────────────────────────────────────────────────────
async def _tts_generate(text: str, filename: str) -> str:
    import edge_tts

    if not filename.endswith(".mp3"):
        filename += ".mp3"
    out = os.path.join(AUDIO_DIR, filename)

    communicate = edge_tts.Communicate(text, voice="en-US-JennyNeural")
    await communicate.save(out)

    snippet = text[:80] + ("…" if len(text) > 80 else "")
    return f"Audio saved to: {out}\nText: \"{snippet}\""


# ── Main ──────────────────────────────────────────────────────────────
async def main() -> None:
    async with mcp.server.stdio.stdio_server() as (read, write):
        await server.run(
            read, write,
            InitializationOptions(
                server_name="english-mcp-server",
                server_version="0.1.0",
            ),
        )

if __name__ == "__main__":
    asyncio.run(main())
