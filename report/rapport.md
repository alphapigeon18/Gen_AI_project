# Football Analyst — un assistant qui lit, agit et se mesure

*Projet IA générative 2026, parcours texte. Brouillon : les chiffres marqués `XX` viennent de
`eval/results/results.md` (`python eval.py`), à reporter avant l'export PDF (4 pages max).*

## 1. Parcours et cas d'usage

Thème « Analyste de football » du sujet. L'assistant répond aux questions sur les Lois du jeu
IFAB 2026/27 et sur le format des données StatsBomb, et prépare l'analyse de matchs de l'Euro
2024 (51 matchs, StatsBomb Open Data). Action à valider : **publier le rapport d'avant-match**.

## 2. Architecture

```
question ─► niveau 0 : prompt ─────────────────────────────► LLM ─► réponse + statut
        ─► niveau 1 : e5 + BM25 (RRF) ─► seuil hors sujet ─► LLM (extraits [S1..S5]) ─► réponse citée / [ABSTAIN]
        ─► niveau 2 : boucle ReAct bornée (8 étapes, 30k tokens)
                 LLM ⇄ outils {search_rules, find_matches, query_events, team_stats,
                               player_stats, make_chart, publish_report*}
                 *irréversible : règles métier (code) ─► pause ─► confirmation utilisateur ─► exécution
        ─► niveau 3 : ReWOO  planificateur (1 appel) ─► exécution parallèle (0 appel) ─► solveur (1 appel)
                 (+1 replanification si une étape échoue ; même confirmation)
tous les niveaux : même contrat answer() → {answer, status, sources, tokens, latency, trace} → JSONL
```

Composants écrits sans framework : la boucle de l'agent, la validation des actions et toute
l'évaluation (métriques, vérification de l'état final, pass^3).

## 3. Choix justifiés par des mesures

- **Découpage par structure du livret** (Loi > sous-section, ~1000 caractères, fil d'Ariane en
  tête) ; vérité terrain par pages, donc indépendante du découpage. Ablation (26 questions) :
  hybride 0,92 Recall@5 / 0,82 MRR, dense seul 0,85 / 0,72 ; les tailles 500/1000/1800 ne
  diffèrent que d'1 ou 2 questions (non significatif). Voir `eval/results/retrieval_ablation.md`.
- **Hybride dense + BM25** : +4 à +7 points de Recall@5 sur le dense seul (termes exacts :
  « throw-in », « statsbomb_xg »).
- **Seuil d'abstention 0,80** : les cosinus e5 sont tassés (répondables 0,84–0,93, absentes
  0,83–0,86, hors sujet ~0,79) : le seuil ne filtre que le hors-sujet, sans appel LLM ; l'absence
  de réponse est décidée par le LLM ([ABSTAIN]).
- **Outils de l'agent sur un cache compact** (3 Mo, 51 matchs) : exécution hors ligne et
  déterministe, condition pour que pass^3 mesure le modèle et pas le réseau.
- **Extension ReWOO** choisie parce qu'au niveau 2 chaque étape renvoie tout l'historique :
  tokens et latence augmentent avec le nombre d'étapes (à mesurer : XX tokens et XX appels par tâche).

## 4. Contrôle des actions (niveau 2 et 3)

- Outils classés par effet : `read` (search_rules, find_matches, query_events), `compute`
  (team_stats, player_stats), `write_local` réversible (make_chart), `irreversible` (publish_report).
- `publish_report` n'est jamais exécuté directement par la boucle : le code vérifie d'abord 6 règles
  métier (match existant, 200 à 5000 caractères, les deux équipes nommées, statistiques calculées
  dans la session, graphiques produits dans la session, un seul rapport par match). Une règle
  violée est renvoyée au modèle comme erreur ; sinon l'exécution se met en pause et attend
  « Approuver » ou « Refuser ». Un appel direct sans confirmation est refusé (défense en profondeur).
- Vérifié hors ligne avec un faux LLM scripté (`tests/test_agent_offline.py`, 10 tests) :
  publication seulement après accord, rien de publié après un refus, règles bloquantes avant
  toute confirmation, erreurs d'outils renvoyées, arrêt aux bornes d'étapes et de tokens.

## 5. Résultats (46 cas : 26 dans les documents, 5 absents, 5 ambigus/hors sujet, 10 tâches × 3 essais)

| Niveau | Recall@5 | Exactitude | Abstention | Succès tâches | pass^3 | Tokens / requête | Latence |
|---|---|---|---|---|---|---|---|
| 0 · LLM seul | — | XX | XX | — | — | XX | XX s |
| 1 · RAG | XX | XX | XX | — | — | XX | XX s |
| 2 · Agent | XX | XX | XX | XX | XX | XX (tâche : XX) | XX s |
| 3 · ReWOO | XX | XX | XX | XX | XX | XX (tâche : XX) | XX s |

Exactitude : règle des faits clés (et juge LLM si son accord avec nos 20 annotations est
suffisant : kappa = XX à mesurer, `eval/results/judge_calibration.md` ; les 20 étiquettes de
référence sont posées par l'équipe). Fidélité : part des réponses
qui citent une source valide = XX.

## 6. Analyse de 5 échecs (à choisir dans `eval/traces/`)

1. **Questions en français (F01, F02)** : la recherche ne retrouve pas la bonne page (BM25 ne
   relie pas français et anglais, e5-small faible en transfert) → réponse absente ou abstention.
2. XX, à choisir après l'évaluation (niveau 0 : chiffre inventé ou règle d'une édition plus ancienne).
3. XX (niveau 2 : outil appelé avec un mauvais argument, erreur renvoyée, correction ou non).
4. XX (niveau 3 : plan construit sur une hypothèse fausse, la replanification unique ne suffit pas).
5. XX (tâche qui échoue sur 1 des 3 essais : instabilité qui fait chuter pass^3).

## 7. Limites et coût

- Un seul modèle (imposé), température 0 ; pass^3 mesuré sans cache.
- Jeu de test écrit par l'équipe, vocabulaire proche du livret (BM25 favorisé).
- La « publication » est simulée (fichier + journal `published.jsonl`), mais passe par les mêmes
  règles et la même confirmation qu'une vraie action.
- Coût : l'agent consomme XX fois les tokens du RAG ; ReWOO XX % de tokens en moins que
  l'agent pour un succès de XX.
