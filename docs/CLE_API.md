# Clé API : pourquoi les résultats ne viennent pas de `gpt-6-luna`

*Les passages entre crochets sont à compléter avant le rendu.*

## Ce qui s'est passé

- Le sujet impose `gpt-6-luna` pour toute génération ; le professeur avait mis une clé partagée à
  disposition de la classe.
- Cette clé a expiré le **[date]**. Message renvoyé par l'API : `[copier le message d'erreur]`.
- Nous avons écrit au professeur le **[date(s) des mails]** pour demander une nouvelle clé, sans
  réponse au **[date]**.

## Ce que nous avons fait

Le code n'a pas changé de modèle : tous les appels passent par `src/llm.py`, client compatible
OpenAI qui lit le modèle (`OPENAI_MODEL`) et l'adresse du service (`OPENAI_BASE_URL`) dans `.env`.
Seul `.env` a été modifié pour utiliser **[modèle]** via **[service]**, offre gratuite.

Trois preuves, à ne pas confondre :

| Preuve | Où | Nature |
|---|---|---|
| Évaluation complète, niveaux 0 à 3, 46 cas | `eval/results/results.md`, `eval/results/results_level*.jsonl`, `eval/traces/*.jsonl` | **mesures réelles** avec [modèle] : réponses, tokens, latence, succès des tâches |
| Contrôle des actions et bornes de la boucle | `tests/` (`python -m pytest`) | **simulation** : faux LLM scripté, aucun appel réseau ; prouve la logique, pas la qualité du modèle |
| Coût avec `gpt-6-luna` | bas de `eval/results/results.md` | **projection** : tokens mesurés × tarif `gpt-6-luna` (0,10 $ / 0,50 $ par million de tokens en entrée / sortie) |

Chaque `results.md` indique en tête le modèle et le service qui ont produit les chiffres, et la
date du run.

## Ce que ce changement de modèle modifie

- **La comparaison entre niveaux reste valide** : même modèle et même protocole pour les quatre
  niveaux, c'est ce que le sujet évalue (ce que chaque technique apporte, coûte, et où elle échoue).
- **Les valeurs absolues dépendent du modèle** : exactitude, succès des tâches et pass^3 ne sont
  pas ceux qu'aurait obtenus `gpt-6-luna`. Les tokens sont comptés avec le tokenizer de
  [modèle], et la latence inclut la file d'attente de l'offre gratuite (les attentes dues aux
  limites de débit, elles, sont exclues de la mesure).
- Le RAG (embeddings `intfloat/multilingual-e5-small`, BM25) tourne en local et ne dépend pas de
  la clé : l'ablation de la recherche (`eval/results/retrieval_ablation.md`) est inchangée.

## Relancer avec `gpt-6-luna` dès qu'une clé est disponible

Dans `.env` :

```
OPENAI_API_KEY=<clé du cours>
# OPENAI_BASE_URL=   (laisser commenté pour OpenAI)
OPENAI_MODEL=gpt-6-luna
LLM_MIN_INTERVAL=0
```

puis `python eval.py`. Le cache disque des réponses inclut le nom du modèle : aucune réponse de
[modèle] n'est réutilisée pour `gpt-6-luna`.
