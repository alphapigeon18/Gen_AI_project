# Passation — première moitié du projet (Mathis → Romain)

État au 7 décembre 2026. Ce document dit ce qui est fait, pourquoi, ce qui a été mesuré,
et ce qu'il reste à faire pour la seconde moitié.

## 1. Ce qui est fait

| Étape | Fichiers | État |
|---|---|---|
| Corpus : extraction + découpage des Lois du jeu 2026/27 et de la doc StatsBomb | `data/download_docs.py`, `src/rag/build_corpus.py` | fait, 434 chunks |
| Client LLM commun (tokens, latence, cache disque) | `src/llm.py` | fait (testé hors ligne, pas encore avec la vraie clé) |
| Contrat de réponse commun + marqueurs de statut | `src/common.py` | fait |
| Niveau 0 : prompt seul | `src/level0/prompt.py`, `src/level0/level0.py` | fait |
| Niveau 1 : embeddings locaux, index, recherche dense + BM25, réponse citée, abstention | `src/rag/index.py`, `src/rag/rag.py` | fait |
| Jeu de test : 36 cas (26 dans les documents, 5 absents, 3 ambigus, 2 hors sujet) | `eval/tests.jsonl` | fait, il manque les 10 tâches de l'agent |
| Métriques + `eval.py` (niveaux 0 et 1) | `eval/metrics.py`, `eval/eval.py` | fait, extensible au niveau 2 |
| Ablation de la recherche (justifie découpage, modèle d'embeddings, mode de recherche, seuil) | `eval/retrieval_ablation.py` → `eval/results/retrieval_ablation.md` | fait, mesuré |
| Tests hors ligne | `tests/test_offline.py` (`python -m pytest`) | 5/5 passent |

**Pas encore lancé : l'évaluation avec le LLM** (pas de `.env` avec la clé sur ce poste).
Dès que la clé est dans `.env` : `python eval/eval.py --limit 3` pour vérifier, puis `python eval/eval.py`.

Anciennes tentatives retirées du dépôt le 17 décembre (elles restent dans l'historique Git) :
`src/rag/prepare_corpus.py` (remplacé par `build_corpus.py` : 105 chunks sur 173 tombaient dans
« Introduction »), `eval/tests_v0_mathis.jsonl` / `eval/tests.json` (anciens 20 cas, repris dans
`tests.jsonl`), `scripts/diagnose_law*.py`, et `src/rag/Data.csv` (mesures de capteurs sans lien
avec le football).

## 2. Le contrat commun (à respecter pour le niveau 2 et l'extension)

Chaque niveau expose `answer(question) -> dict` avec :

```
answer   texte affiché (sans marqueur)
status   "answered" | "abstained" | "clarify" | "refused"
sources  [{tag, id, source, doc, section, subsection, pages, text}]   ([] au niveau 0)
tokens   {tokens_in, tokens_out, llm_calls}
latency  secondes, de bout en bout
trace    liste d'étapes [{step, ...}] -> écrite en JSONL par eval.py
```

Le modèle signale une non-réponse par un marqueur en début de réponse (`[ABSTAIN]`,
`[CLARIFY]`, `[OUT_OF_SCOPE]`, instructions dans `src/common.py`) : abstention,
demande de précision et refus se mesurent par du code, de la même façon à chaque niveau.

Tous les appels LLM passent par `src/llm.chat()` (modèle lu dans `.env`). Il accepte
`tools=` et `tool_choice=` et renvoie `tool_calls` : il sert tel quel à la boucle d'agent.
Le cache disque est actif par défaut ; **pour pass^3, appeler avec `cache=False`**, sinon
les 3 essais renvoient la même réponse.

## 3. Choix et mesures

### Découpage (`build_corpus.py`)
Le livret IFAB porte un pied de page « Laws of the Game 2026/27 | Law 12 | Fouls and
Misconduct » une page sur deux : il donne la section de chaque page. Dans une Loi, les
titres numérotés (« 1. Direct free kick ») donnent les sous-sections. On découpe par
section, puis sous-section, puis par taille (~1000 caractères, chevauchement 150), et
chaque chunk commence par son fil d'Ariane (« Law 12 - Fouls and Misconduct > 1. Direct
free kick ») pour que BM25 et les embeddings voient le numéro et le titre de la Loi.
Chaque chunk garde ses numéros de page : c'est ce qui est cité et ce qui sert de vérité
terrain (indépendante du découpage, donc comparaison équitable des découpages).

### Résultats de l'ablation (26 questions répondables, Recall@5 / MRR)

| Configuration | Dense | BM25 | Hybride (RRF) |
|---|---|---|---|
| structure 1000, e5-small (retenu) | 0,85 / 0,72 | 0,92 / 0,83 | 0,92 / 0,82 |
| structure 500, e5-small | 0,92 / 0,78 | – | 0,92 / 0,87 |
| structure 1800, e5-small | 0,92 / 0,80 | – | 0,92 / 0,85 |
| fenêtre fixe 1000, e5-small | 0,88 / 0,78 | – | 0,92 / 0,81 |
| structure 1000, MiniLM-L12 | 0,88 / 0,72 | – | 0,96 / 0,85 |

Ce qu'on en tire (à reprendre dans le rapport) :
- **L'hybride bat le dense seul partout** (+4 à +7 points de Recall@5) : les questions
  contiennent des termes exacts (« throw-in », « statsbomb_xg ») que BM25 retrouve.
- **BM25 seul fait aussi bien que l'hybride sur ces questions** : elles reprennent le
  vocabulaire du livret. C'est une limite du jeu de test, pas une preuve que le dense est
  inutile.
- **Les 2 questions en français (F01, F02) échouent dans presque toutes les
  configurations** : BM25 ne peut pas apparier français et anglais, et e5-small est faible
  en transfert entre langues ici. C'est un échec mesuré, bon candidat pour l'extension
  (traduction / réécriture de la requête, HyDE, ou reranking) : le gain se mesure
  directement avec `retrieval_ablation.py`.
- Les écarts entre tailles de chunks (1 ou 2 questions sur 26) ne sont pas significatifs.
  On garde 1000 caractères : un chunk contient en général une règle entière (listes du
  type « les joueurs doivent être : … »), ce qui compte pour l'exactitude. 500 a le
  meilleur MRR et coûte moins de tokens : **à trancher avec l'exactitude une fois la clé
  disponible**.
- e5-small est gardé (choix de l'équipe, multilingue, 384 dimensions, CPU) ; MiniLM fait
  jeu égal en hybride, sans gain net.

### Seuil d'abstention
Les cosinus e5 sont tassés : questions répondables 0,84 à 0,93 (les deux en français sont
les plus basses), questions du domaine
dont la réponse est absente 0,83 à 0,86, hors sujet ~0,79. Un seuil ne sépare donc pas
« absent » de « répondable » sans en perdre. Deux barrières :
1. sous 0,80 (`RAG_MIN_SCORE`) : la question est loin de tout le corpus → refus hors sujet
   **sans appel au LLM** (garde 100 % des questions répondables) ;
2. au-dessus : le LLM reçoit les extraits et doit répondre `[ABSTAIN]` s'ils ne contiennent
   pas la réponse.

## 4. Ce qu'il reste (seconde moitié)

1. **Lancer l'éval des niveaux 0 et 1 avec la clé**, regarder les échecs (traces dans
   `eval/traces/`). Trancher la taille de chunk (500 vs 1000) sur l'exactitude.
2. **Données StatsBomb Euro 2024** avec `statsbombpy` + cache JSON local (pour l'agent).
3. **Niveau 2 (agent)** dans `src/agent/` : ≥ 3 outils en schéma JSON (requête sur les
   événements, statistiques, graphique, `publish_report` qui agit), boucle bornée écrite
   sans framework (`AGENT_MAX_STEPS`, `AGENT_MAX_TOKENS` déjà dans `.env.example`), erreurs
   d'outils renvoyées au modèle, confirmation avant `publish_report`, traces JSONL. L'agent
   peut appeler `src.rag.rag.retrieve()` comme outil pour les questions de règles.
4. **10 tâches multi-étapes** dans `tests.jsonl` (`"type": "task"`), avec une clé `check`
   qui nomme une fonction de vérification de l'état final ; compléter les `TODO(level2)`
   de `eval/eval.py` (exécuter 3 fois avec `cache=False`, succès, pass^3).
5. **Juge LLM** (`eval.py --judge`, déjà codé) : l'étalonner sur 20 cas annotés à la main.
6. Interface Streamlit (`app.py`) : niveau, réponse, sources, coûts, trace.
7. Extension (niveau 3), rapport, vidéo. Rappel : le sujet demande `python eval.py` en une
   commande ; aujourd'hui c'est `python eval/eval.py` (un `eval.py` à la racine entrerait en
   conflit avec le paquet `eval/`, garder la commande du README).

## 5. Format d'un cas de test

```json
{"id": "L03", "type": "in_docs", "question": "...", "reference_answer": "...",
 "key_facts": [["9.15", "10 yd"]],            // chaque groupe doit apparaître (une des variantes)
 "gold": [{"doc": "laws_of_the_game_2026_27.pdf", "pages": [97]}],
 "expected_status": ["answered"], "tags": ["law8"]}
```
Types : `in_docs`, `absent` (attendu `abstained`), `ambiguous` (`clarify`), `off_topic`
(`refused`), `task` (agent, à ajouter).

## 6. Note technique

La bibliothèque `torch` du `.venv` était cassée (`torch_cpu.dll` manquant, sans doute à
cause de la synchronisation OneDrive du dossier) ; elle a été réinstallée. Si l'erreur
`WinError 126 ... shm.dll` revient : `uv pip install --python .venv/Scripts/python.exe
--reinstall-package torch torch==2.15.0`, ou sortir le `.venv` du dossier OneDrive.

---

# Seconde moitié — état au 14 décembre 2026

| Étape | Fichiers | État |
|---|---|---|
| Données Euro 2024 (51 matchs) : téléchargement + cache compact (3 Mo, gardé dans le dépôt) | `src/agent/data.py` | fait |
| 7 outils en schéma JSON, classés par effet (read / compute / write_local / irreversible) | `src/agent/tools.py`, `src/agent/charts.py` | fait |
| Règles métier de `publish_report` vérifiées par du code (match existant, 200–5000 caractères, les deux équipes nommées, stats calculées dans la session, graphiques produits dans la session, pas de doublon) | `tools.check_report_rules` | fait |
| Niveau 2 : boucle bornée sans framework (AGENT_MAX_STEPS, AGENT_MAX_TOKENS), erreurs renvoyées au modèle, pause + confirmation avant l'action irréversible, traces | `src/agent/agent.py` | fait |
| 10 tâches multi-étapes (T01–T10) + vérification de l'état final par du code | `eval/tests.jsonl`, `eval/task_checks.py` | fait (46 cas) |
| eval : niveaux 2 et 3, tâches × 3 essais sans cache, succès, pass^3, tokens et latence par tâche | `eval/eval.py`, `eval.py` (racine) | fait |
| Niveau 3 : ReWOO (planificateur, exécution parallèle, solveur, 1 replanification max) | `src/extension/rewoo.py` | fait |
| Interface Streamlit (niveaux 0–3, sources, coûts, trace, boutons Approuver / Refuser) | `app.py` | fait |
| Calibrage du juge sur 20 cas annotés | `eval/judge_calibration.py` | script fait, **annotation à faire** |
| Brouillon du rapport et script de la vidéo | `report/rapport.md`, `report/video_script.md` | fait, **chiffres à remplir** |
| Tests hors ligne (faux LLM scripté) | `tests/test_agent_offline.py` | 10/10 passent |

`python eval.py` à la racine marche : le paquet `eval/` est prioritaire sur `eval.py` à l'import.
AGENT_MAX_TOKENS passe à 30 000 : un rapport complet demande ~6 appels dont l'historique grossit.

## Ce qui reste, dans l'ordre (il faut la clé dans `.env`)

1. `python -m pytest` (doit donner 15 passés), puis `python eval.py --levels 2 3 --ids T01 T07 --trials 1`.
2. `python eval.py` : le tableau complet (`eval/results/results.md`) et les traces.
3. Trancher la taille de chunk 500 vs 1000 sur l'exactitude (`RAG_...`, `retrieval_ablation.py`).
4. `python eval/judge_calibration.py sample --level 1`, annoter les 20 lignes à la main, puis `score`.
5. Remplir les `XX` de `report/rapport.md`, choisir 5 échecs dans `eval/traces/`, exporter en PDF.
6. Tourner la vidéo avec `report/video_script.md`.
7. Commit + push (aucune clé dans le dépôt : `.env` est ignoré).

---

# Clôture — état au 17 décembre 2026

| Étape | État |
|---|---|
| Clé du cours expirée → évaluation avec `gpt-6-luna` sur une clé de l'équipe | fait (`docs/CLE_API.md`) |
| Correctifs du premier run réel : `reasoning_effort=none` partout, `OPENAI_BASE_URL` vide ignoré, relances sur 429 | fait |
| Évaluation complète des niveaux 0 à 3 (46 cas, tâches × 3 essais), traces commitées | fait (`eval/results/`, `eval/traces/`), ≈ 0,06 $ |
| Vérification du corpus : ablation refaite sur Colab, chiffres identiques à ceux du 7 décembre | fait |
| Rapport : tableau, schéma d'architecture, 5 échecs analysés, limites et coût | fait (`report/rapport.md` → `report/rapport.pdf`) |
| Exécution sans installation locale | `notebooks/run_colab.ipynb` |
| Juge LLM étalonné sur 20 cas annotés | non fait : exactitude par règles seulement (signalé dans le rapport) |
| Taille de chunk 500 vs 1000 | gardé 1000 (écart non significatif dans l'ablation) |
| Vidéo de démonstration | à tourner (`report/video_script.md`) |
