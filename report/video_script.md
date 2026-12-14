# Vidéo de démonstration (3 à 5 min) — script

Lancer `streamlit run app.py`, niveau choisi dans la barre latérale.

1. **(0:00–0:30) Présentation** : le thème, les 4 niveaux, le tableau `eval/results/results.md`.
2. **(0:30–1:15) Cas réussi, niveaux 0 puis 1** : « How far from the ball must the opponents be at a
   kick-off? ». Niveau 0 : pas de source. Niveau 1 : 9,15 m avec la source [S1] (Loi 8, page affichée), coûts.
3. **(1:15–1:45) Abstention** : « Which Law changes did the IFAB approve at its 2030 Annual General
   Meeting? » au niveau 1 → statut « abstention ». Puis « recipe for a chocolate cake » → hors sujet, 0 token.
4. **(1:45–3:00) Tâche en plusieurs étapes avec sa trace, niveau 2** : « Publish a pre-match report for
   the Euro 2024 final Spain vs England, based on both teams' semi-final statistics, with a shot map of
   Spain's semi-final ». Montrer la trace (find_matches, team_stats, make_chart), la carte des tirs.
5. **(3:00–3:40) Action validée** : l'encadré de confirmation, cliquer « Approve and publish », montrer le
   fichier dans `outputs/ui/published/`. Refaire avec « Decline » : rien n'est publié.
6. **(3:40–4:30) Niveau 3** : la même tâche en ReWOO, comparer appels LLM / tokens / latence ; un échec
   analysé (trace). Conclusion : ce que chaque niveau apporte et coûte.
