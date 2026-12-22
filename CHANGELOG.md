# Changelog

## [1.1.0] - 2026-12-22

- Callers are handed to a person when the language model fails, times out or returns nothing usable. Before, they heard silence
- Malformed tool arguments no longer cancel a hand-off
- Routing evaluation: 60 labelled caller messages, keyword-rules baseline and an LLM runner

## [1.0.0] - 2025-06-04

- CI workflow with pytest (59 tests)
- MIT license and contributing guide
- Production voice agent: STT → FAQ RAG → LLM → TTS with urgency routing
