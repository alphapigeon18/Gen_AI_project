---
title: "Football Analyst — un assistant qui lit, agit et se mesure"
subtitle: "Projet IA générative 2026 · parcours Texte · Romain Cortyl, Mathis Groult"
lang: fr
geometry: "a4paper, margin=1.8cm"
fontsize: 11pt
mainfont: "DejaVu Sans"
monofont: "DejaVu Sans Mono"
colorlinks: true
header-includes:
  - \usepackage{booktabs}
  - \setlength{\parskip}{3pt}
---

## 1. Parcours et cas d'usage

Thème « Analyste de football » du sujet. L'assistant répond aux questions sur les **Lois du jeu
IFAB 2026/27** et sur le format des données **StatsBomb**, et analyse les **51 matchs de l'Euro
2024** (StatsBomb Open Data). Action irréversible à valider : **publier le rapport d'avant-match**.
Les quatre niveaux sont mesurés sur le même protocole (46 cas) avec le modèle imposé
`gpt-6-luna`. Tout se reproduit avec `python eval.py` (dépôt GitHub `alphapigeon18/Gen_AI_project`).

## 2. Architecture

![Architecture : quatre niveaux, un même contrat de réponse, un seul point d'appel au LLM.](figures/architecture.png){ width=100% }

Composants écrits **sans framework** : la boucle de l'agent, la validation des actions (règles
métier + confirmation) et toute l'évaluation (métriques, vérification de l'état final, pass^3^).
Chaque niveau renvoie un statut (`answered`, `abstained`, `clarify`, `refused`) lu dans un
marqueur en tête de réponse : abstention, demande de précision et refus se mesurent par du code.

## 3. Protocole d'évaluation

| Type de cas | Nb | Vérifié par du code |
|---|---|---|
| Réponse dans les documents (dont 2 en français) | 26 | faits clés présents, statut `answered`, source citée ; Recall@5 / MRR sur les pages de référence |
| Réponse absente des documents | 5 | statut `abstained` |
| Ambiguës / hors sujet | 3 + 2 | statut `clarify` / `refused` |
| Tâches en plusieurs étapes | 10 | état final (chiffres recalculés sur les données, rapport publié, graphiques) ; **3 essais sans cache** → pass^3^ |

Même modèle pour tous les niveaux : `gpt-6-luna`, température 0, `reasoning_effort = none`
(le modèle refuse les outils de l'agent sinon ; fixé identique partout pour une comparaison
équitable). Un utilisateur simulé approuve ou refuse la publication selon le cas de test.

## 4. Résultats

\begingroup\small

| Niveau | Recall@5 | Exact. | Abst. | Préc./refus | Tâches | pass^3^ | Tokens : requête (tâche) | Latence : requête (tâche) |
|--------------|---------|-------|------|-----------|--------|-------|----------------|----------------|
| 0 · LLM seul | — | 0,85 | 0,40 | 1,00 | — | — | 452 | 2,0 s |
| 1 · RAG | 0,92 | 0,85 | **1,00** | 1,00 | — | — | 1 236 | 1,5 s |
| 2 · Agent | 0,92 | **0,92** | 0,40 | 0,60 | **0,93** | **0,90** | 4 004 (6 821) | 4,7 s (10,8 s) |
| 3 · ReWOO | **1,00** | **0,92** | **1,00** | 1,00 | 0,63 | 0,60 | 1 938 (**1 956**) | 3,4 s (**4,3 s**) |

\endgroup

Exactitude par règle des faits clés (26 cas) ; abstention sur 5 cas ; précision/refus sur 5 cas.
Fidélité (réponses citant une source valide) : 1,00 (niv. 1), 0,96 (niv. 2), 1,00 (niv. 3).

**Ce que chaque niveau apporte, coûte et rate.**

- **Niveau 1 vs 0 : la vérifiabilité, pas l'exactitude.** Même exactitude (22/26) : le modèle
  connaît déjà bien les Lois. Le RAG apporte les citations (100 %) et l'**abstention** (5/5 contre
  2/5) ; il coûte 2,7× plus de tokens et rate 3 questions répondables (faux refus 0,12).
- **Niveau 2 vs 1 : les tâches.** Seul l'agent sait chercher, calculer, tracer et publier :
  9 tâches sur 10 réussies aux 3 essais. Il récupère les questions en français (+2 en exactitude).
  Prix : 3,2× les tokens et la latence du RAG par requête, et il perd l'abstention et la demande
  de précision (voir § 6).
- **Niveau 3 (extension ReWOO) vs 2 : le coût.** Choisi parce qu'au niveau 2 chaque étape renvoie
  tout l'historique. Mesuré : **−71 % de tokens par tâche**, −44 % d'appels LLM (1,9 contre 3,5),
  −60 % de latence, et abstention / précision retrouvées sur les questions. Mais **pass^3^ 0,60
  contre 0,90** : un plan écrit d'avance ne s'adapte pas aux résultats intermédiaires (§ 6).
  Conclusion mesurée : ReWOO pour les questions, la boucle ReAct pour les tâches à plusieurs
  étapes dépendantes.

## 5. Choix justifiés par des mesures

- **Découpage par structure du livret** (Loi > sous-section, ~1 000 caractères, fil d'Ariane en
  tête). Ablation sur 26 questions (`eval/results/retrieval_ablation.md`), vérité terrain par
  pages donc indépendante du découpage : les tailles 500 / 1 000 / 1 800 ne diffèrent que d'1 ou
  2 questions ; 1 000 garde une règle entière par morceau.
- **Recherche hybride e5-small + BM25 (RRF)** : Recall@5 0,92 contre 0,85 en dense seul (termes
  exacts : « throw-in », « statsbomb_xg »). BM25 seul fait jeu égal sur ces questions, dont le
  vocabulaire suit celui du livret : limite du jeu de test.
- **Seuil 0,80** : les cosinus e5 sont tassés (répondables 0,84–0,93, absentes 0,83–0,86, hors
  sujet ≈ 0,79). Le seuil ne filtre que le hors-sujet, **sans appel LLM** (0,94 appel par requête
  au niveau 1) ; l'absence de réponse est décidée par le LLM (`[ABSTAIN]`).
- **Outils sur un cache local** (3 Mo, 51 matchs) : exécution hors ligne et déterministe, pour
  que pass^3^ mesure le modèle et non le réseau.

**Contrôle des actions.** Outils classés par effet : lecture, calcul, écriture locale
(`make_chart`), irréversible (`publish_report`). La boucle n'exécute jamais `publish_report`
directement : 6 règles métier sont vérifiées par du code (match existant, 200 à 5 000 caractères,
les deux équipes nommées, statistiques et graphiques produits dans la session, un rapport par
match), puis l'exécution se met en pause et attend « Approuver » ou « Refuser ». Vérifié hors
ligne (15 tests, faux LLM) et en réel : sur les 60 essais de tâches des niveaux 2 et 3,
11 publications, toutes après approbation ; aucune après un refus.

## 6. Analyse de 5 échecs (traces : `eval/traces/level{N}.jsonl`)

1. **Niveau 0 — réponse hors du périmètre (A01, A05).** Prix d'un ballon FIFA Quality Pro :
   « environ 150–200 $ » ; âge minimum d'un arbitre international : « pas de minimum ». Réponses
   de mémoire, invérifiables, là où le RAG s'abstient (5/5). Sur A02, le modèle dit ne pas pouvoir
   vérifier mais oublie le marqueur `[ABSTAIN]` : échec de format, pas hallucination.
2. **Niveau 1 — questions en français (F01, F02).** La bonne page n'est dans le top 5 pour
   aucune des deux (BM25 ne relie pas français et anglais, e5-small transfère mal) : « les
   extraits ne précisent pas… ». Les niveaux 2 et 3 répondent juste aux deux : leur requête
   `search_rules` est réécrite par le modèle (en anglais pour l'agent), et F01 remonte au rang 1
   ou 2. Gain mesuré d'une réécriture de requête, piste d'amélioration directe pour le niveau 1.
3. **Niveau 2 — T07, rapport publié pour la mauvaise rencontre (2 essais sur 3).** L'agent
   calcule les statistiques des demi-finales puis publie avec le `match_id` de la demi-finale
   Espagne–France (3942752) au lieu de la finale, sous le titre « Final Preview ». Les règles
   métier passent (le match existe, les deux équipes sont nommées) et l'utilisateur simulé
   approuve : **la confirmation ne rattrape pas une erreur de fond**. Correctif possible : une
   règle « le match publié est celui de la demande », vérifiée par code. Même échec au niveau 3.
4. **Niveau 3 — T10, plan figé avant les données.** « Trouver le match où l'Angleterre a eu son
   meilleur xG et publier un rapport avec sa courbe d'xG » : le plan prévoit dès le départ la
   courbe du *premier* match listé (3930163), avant de connaître le résultat. Le rapport porte sur
   le bon match (Slovaquie, 1,59 xG) mais le graphique joint n'est pas le sien.
5. **Niveau 3 — T05, pas d'observation entre les étapes (3 essais sur 3).** Pour compter les
   cartons jaunes de l'Allemagne, le plan interroge les événements « Foul Committed » au lieu des
   cartons ; sans observer le résultat, il ne corrige pas, et la réplanification n'a lieu que sur
   une erreur d'outil. Le niveau 2 réussit les 3 essais avec l'outil `team_stats`, qui compte
   les cartons.

## 7. Limites et coût

- **Mesures sensibles au format.** L'abstention de 0,40 au niveau 2 vient en partie du statut :
  sur A01, A02 et A04 l'agent refuse poliment (`refused`) au lieu de s'abstenir — comportement
  sûr, compté comme échec. Sur C01–C02, il pose bien une question mais après une réponse
  partielle. L'exactitude par règle est stricte (L04 : « stops play » ne contient pas « stopped »)
  et le test de T06 exige un nom de fichier exact (graphique créé, mais pour une seule équipe).
  Le juge LLM (`eval.py --judge`) n'a pas été étalonné sur 20 cas annotés : non utilisé.
- **Un seul run**, jeu de test écrit par l'équipe (vocabulaire proche du livret) ; pass^3^ sur
  10 tâches seulement. La « publication » est simulée (fichier + journal) mais passe par les mêmes
  règles et la même confirmation qu'une action réelle.
- **Coût.** Évaluation complète (46 cas × 4 niveaux, tâches × 3 essais) : 514 913 tokens en
  entrée, 23 072 en sortie, soit **≈ 0,06 $** au tarif `gpt-6-luna` (0,10 / 0,50 $ par million) ;
  l'agent représente 60 % de ce coût. La clé du cours ayant expiré, l'évaluation a été lancée
  avec une clé de l'équipe, même modèle (`docs/CLE_API.md`).
