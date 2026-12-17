# Demo video (3–5 min) — script

Screen capture of the Streamlit app (`streamlit run app.py`, or section 11 of
`notebooks/run_colab.ipynb` for a public link from Colab), voice recorded afterwards,
three full-screen stills (1920×1080) between scenes. Target length: about 4 min 30.

The brief asks for: a successful case, an abstention, a multi-step task with its trace,
a validated action (+ the levels on the same request, a failure analysed).

## Before recording

- Run each question once before recording: answers come from the disk cache the second time,
  so the demo is fast and identical to what you rehearsed. Level 2 and 3 tasks are not cached.
- Zoom the browser to 125 % so the text is readable in the video; hide bookmarks and other tabs.
- Live answers can differ from the evaluation run (the model is not fully deterministic). If a
  scene does not behave as below, say what it did and rely on the measured numbers (still 2).

## Scenes

| Time | Screen | Narration (read aloud) |
|---|---|---|
| 0:00–0:25 | **Still 1** — title and architecture | "This is Football Analyst, our generative AI project on the text track. It answers questions about the IFAB Laws of the Game and analyses the fifty-one matches of Euro 2024. We built it in four levels — the model alone, RAG, a tool-using agent, and a plan-then-execute extension — and every level is measured on the same forty-six test cases with gpt-6-luna." |
| 0:25–0:45 | App, **level 0**, question: *How far from the ball must the opponents be at a kick-off?* | "First, a rules question with the model alone. The answer is right — nine fifteen — but nothing tells us where it comes from." |
| 0:45–1:10 | Same question, **level 1**. Open the source [S1] expander, point at the page number and the cost metrics | "With RAG, the answer cites its source: Law 8, with the page. Every answer at this level cites a valid source. It costs almost three times more tokens than the model alone." |
| 1:10–1:25 | **Level 0**, question: *How much does an official FIFA Quality Pro match ball cost?* | "Now a question whose answer is not in our documents. The model alone gives a price from memory, which nobody can verify." |
| 1:25–1:40 | Same question, **level 1** → status *abstained* | "RAG abstains instead. Over the five questions of this kind, it abstained five times out of five; the model alone, only twice." |
| 1:40–2:40 | **Level 2**, question: *Find the Euro 2024 match in which England had their highest xG, and publish a short report on it with its xG timeline chart attached.* Open the trace while it runs; show the chart | "A multi-step task, with the agent. The trace shows every step: it lists England's matches, computes the statistics of each one, observes that the round of sixteen against Slovakia has the highest xG, then draws the xG timeline of that match. The loop is written without a framework, bounded in steps and tokens." |
| 2:40–3:15 | The confirmation box. Click **Approve and publish**, show the published report | "Publishing is irreversible, so the agent never does it alone. Business rules are first checked in code — the match exists, both teams are named, the statistics and the chart come from this session — then the run pauses and waits for my decision. I approve: the report is published. Had I declined, nothing would have been published; in the evaluation, all eleven publications came after an approval." |
| 3:15–3:45 | Same task, **level 3** (ReWOO). Point at LLM calls, tokens, latency | "The same task with our extension, ReWOO. The model writes the whole plan in one call, the tools run in parallel, and a second call writes the answer: two or three LLM calls instead of five, and about four times fewer tokens." |
| 3:45–4:10 | **Still 3** — the failure, from the trace | "But look at its plan: the chart is scheduled for the first match in the list, before the plan knows which match is the best one. The report is about the right match, but the attached chart is not its own. It failed this task in all three runs; the agent, which observes each result, succeeded three times out of three." |
| 4:10–4:35 | **Still 2** — results | "So each level has a price. RAG does not make answers more exact here, but it makes them verifiable and it knows when to abstain. Only the agent completes tasks, with a pass-cubed of 0.9, at three times the tokens. ReWOO cuts the cost of a task by seventy-one percent, but drops to 0.6, because its plan cannot adapt. The full evaluation cost about six cents. Thank you." |

## Editing (Clipchamp)

1. Record the screen once per scene (Windows: Clipchamp → Record → Screen); keep takes short.
2. Record the narration as separate audio clips, one per scene, and place them under the video.
3. Cut the waits while the model answers; keep the trace scrolling visible.
4. Insert the stills at 0:00, 3:45 and 4:10; export in 1080p.
