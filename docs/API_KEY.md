# API key: how the results were produced

*The two dates in brackets must be filled in before submission.*

## What happened

- The brief requires `gpt-6-luna` for every generation; the lecturer had shared a key with the
  class.
- That key expired on **[date]**. We emailed the lecturer on **[date(s) of the emails]** to ask for
  a new one, without an answer.
- So as not to submit a project without measurements, the team used **its own OpenAI key**, with
  the **same model, `gpt-6-luna`**, on capped prepaid credit (no other model was used).

## What this changes

Nothing in the protocol: same model, same code, same test set. Only the key differs.
`eval/results/results.md` states the model, endpoint and run date at the top.

Two settings had to be fixed during the first real run (commits of 17 December):
- `reasoning_effort = none` for **every** level: `gpt-6-luna` rejects the agent's tools on
  `/v1/chat/completions` without it (error 400). Setting it everywhere keeps the levels comparable
  (`LLM_REASONING_EFFORT` in `.env`).
- An empty `OPENAI_BASE_URL=` line in `.env` caused a connection error: it is now ignored.

## Cost

Full evaluation (46 cases × 4 levels, 10 tasks × 3 runs at levels 2 and 3): 514,913 input tokens
and 23,072 output tokens, i.e. about **US$0.06** at the `gpt-6-luna` price (US$0.10 / 0.50 per
million tokens). Breakdown per level at the bottom of `eval/results/results.md`.

## Reproduce

With a key in `.env` (`OPENAI_API_KEY=…`, `OPENAI_MODEL=gpt-6-luna`): `python eval.py`.
Without a local install (for example on a PC where `torch` is blocked): `notebooks/run_colab.ipynb`
runs the whole chain on Google Colab (corpus, checks, evaluation, export of the results).
