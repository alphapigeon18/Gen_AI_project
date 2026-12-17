# Clé API : comment les résultats ont été produits

*Les deux dates entre crochets sont à compléter avant le rendu.*

## Ce qui s'est passé

- Le sujet impose `gpt-6-luna` pour toute génération ; le professeur avait mis une clé partagée à
  disposition de la classe.
- Cette clé a expiré le **[date]**. Nous avons écrit au professeur le **[date(s) des mails]** pour
  en demander une nouvelle, sans réponse.
- Pour ne pas rendre un projet sans mesures, l'équipe a utilisé **sa propre clé OpenAI**, avec le
  **même modèle `gpt-6-luna`**, sur un crédit prépayé plafonné (aucun autre modèle n'a été utilisé).

## Ce que cela change

Rien pour le protocole : même modèle, même code, même jeu de test. Seule la clé diffère.
`eval/results/results.md` indique en tête le modèle, le service et la date du run.

Deux réglages ont dû être fixés lors du premier run réel (commits du 17 décembre) :
- `reasoning_effort = none` pour **tous** les niveaux : `gpt-6-luna` refuse les outils de l'agent
  sur `/v1/chat/completions` sans ce réglage (erreur 400). Le fixer partout garde les niveaux
  comparables (`LLM_REASONING_EFFORT` dans `.env`).
- Une ligne `OPENAI_BASE_URL=` vide dans `.env` provoquait une erreur de connexion : elle est
  désormais ignorée.

## Coût

Évaluation complète (46 cas × 4 niveaux, 10 tâches × 3 essais aux niveaux 2 et 3) :
514 913 tokens en entrée et 23 072 en sortie, soit environ **0,06 $** au tarif `gpt-6-luna`
(0,10 $ / 0,50 $ par million de tokens). Détail par niveau en bas de `eval/results/results.md`.

## Reproduire

Avec une clé dans `.env` (`OPENAI_API_KEY=…`, `OPENAI_MODEL=gpt-6-luna`) : `python eval.py`.
Sans installation locale (PC où `torch` est bloqué, par exemple) : `notebooks/run_colab.ipynb`
refait toute la chaîne sur Google Colab (corpus, vérifications, évaluation, export des résultats).
