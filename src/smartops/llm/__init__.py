"""LLM explanation interface: explain one staffing recommendation in plain English.

AI-assisted: Drafted and reviewed by Suhani Ingle and Claude (Claude Code).
Original work for SmartOps-Health.

Design rule: code computes, the LLM only explains. `facts.py` turns the frozen model's saved
validation forecasts and the existing staffing functions into a small dict of rounded numbers
(the "facts"). Later steps add a deterministic template explanation, a number check that rejects
any LLM sentence containing a number not in the facts, a Claude client that logs every call to
`llm/calls.jsonl` (so graders can replay with no API key), and a 30-case evaluation. This layer
only READS saved outputs: it never fits, tunes or changes a model, and never reads the test set.
"""
