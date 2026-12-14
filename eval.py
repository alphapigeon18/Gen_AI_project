"""One command to reproduce the results table:   python eval.py   (same options as eval/eval.py)

Runs every level (0 LLM only, 1 RAG, 2 agent, 3 ReWOO extension) on the same tests.jsonl and
writes eval/results/results.md. Needs OPENAI_API_KEY in .env. See eval/eval.py for options.
(`import eval` below resolves to the eval/ package, which takes precedence over this file.)
"""

from eval.eval import main

if __name__ == "__main__":
    main()
