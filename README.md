# Expert Profiler

Place les experts d'un modèle MoE sur plusieurs GPU, la mémoire système ou un GPU distant, selon l'usage réel qu'en font vos activités. Le routeur, la quantification et le contexte du modèle ne changent pas.

État : en développement. Il faut le moteur llama.cpp modifié fourni avec le projet. Seule l'architecture `qwen4exp` a été validée avec un vrai modèle. 70 autres architectures MoE sont acceptées avec un avertissement : leurs calculs ont été vérifiés sur de petits modèles de test, leur vitesse n'a pas été mesurée.

## Installation

Python 3.10 ou plus récent.

```
pip install .
```

## Application

```
python -m expert_profiler ui lancement.bat
```

1. Ouvrir le BAT qui lance `llama-server`. Il n'est jamais modifié.
2. Onglet Activités : cocher, pondérer, enregistrer.
3. Onglet Placement : donner la mémoire réservée aux experts sur chaque périphérique, calculer, créer un nouveau BAT.
4. Onglet Mesures : comparer avec la configuration d'origine.
5. Onglet Experts : suivre les activations réelles du serveur.

## Apprendre de ses sessions

Désactivé par défaut. Tout reste sur la machine, et aucun texte n'est enregistré : seulement les numéros des experts utilisés.

- **Sessions futures :** cocher « Apprendre de mes sessions » avant de créer le lanceur ou de lancer le serveur. Le moteur note une passe sur 16. Coût mesuré sur la machine de développement : environ 0,5 % de vitesse.
- **Sessions passées :** « Importer des sessions... », ou la commande `learn`. Formats : `hermes sessions export fichier.jsonl` (Hermes Agent), trajectoires Hermes, messages OpenAI, ShareGPT. Le modèle relit le texte ; les appels d'outils ne sont jamais exécutés. Refusé avec un GPU distant.
- **Contrôle :** les sessions les plus récentes servent à vérifier le placement calculé avec les autres. Sans gain net estimé, les utilisations cochées sont gardées.
- « Effacer mes sessions » supprime tout ce qui a été appris pour ce modèle.

## Ligne de commande

```
python -m expert_profiler inspect modele.gguf
python -m expert_profiler devices chemin/llama-server
python -m expert_profiler profile lancement.bat applications agent -o profils
python -m expert_profiler profile lancement.bat applications agent --part validation -o profils
python -m expert_profiler optimize modele.gguf profils/applications.npz=70 profils/agent.npz=30 --target CUDA0=8000 --target CUDA1=6300 --target CPU=8000 -o plan.json
python -m expert_profiler learn lancement.bat export-hermes.jsonl --dry-run -o donnees
python -m expert_profiler launcher lancement.bat --plan plan.json --server chemin/llama-server -o nouveau.bat
```

Fichiers : un **profil d'activité** (`.npz`) décrit l'usage des experts et peut servir sur une autre machine avec le même modèle. Un **plan** (`.json`) associe chaque expert à un périphérique. Le fichier `.placement` est la version lue par le moteur.

## Variables du moteur

| Variable | Rôle |
|---|---|
| `LLAMA_EXPERT_PLACEMENT` | fichier `.placement` |
| `LLAMA_EXPERT_PARALLEL` | calcul simultané des groupes d'experts (activé par défaut avec un placement) |
| `LLAMA_EXPERT_PARTIAL_SUM` | chaque périphérique envoie une somme au lieu d'une sortie par expert (désactivé par défaut) |
| `LLAMA_EXPERT_TRACE` | trace binaire des experts choisis : un fichier, ou un dossier qui reçoit un fichier par lancement |
| `LLAMA_EXPERT_TRACE_EVERY` | une passe enregistrée sur n (1 par défaut) |
| `LLAMA_EXPERT_STATS` | temps et attentes par passe, en CSV |

## Limites connues

- Un expert placé sur le CPU n'est pas calculé avec les mêmes arrondis que sur un GPU : le texte généré peut différer. L'écart mesuré est du même ordre que celui d'un changement de taille de lot.
- Un seul périphérique RPC.
- Le RPC de llama.cpp n'est ni chiffré ni authentifié : ne pas l'exposer hors du réseau local.
- Une trace décrit les choix du routeur, pas le texte. Les prompts importés restent sur la machine.

## Tests

```
python -m unittest discover -t . -s tests
```
