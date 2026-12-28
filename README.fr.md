# GartyMoE

**Smarter expert placement. Faster local AI.** · [English](README.md)

GartyMoE fait tourner de grands modèles Mixture-of-Experts sur les cartes graphiques que vous avez déjà. Il observe quels experts vos usages sollicitent vraiment, place ceux-là sur les périphériques les plus rapides, laisse les autres en mémoire vive, puis mesure le résultat sur votre machine.

Le routeur, la quantification, le contexte et le nombre d'experts par token ne sont jamais modifiés.

> **Version expérimentale 0.1.15.** Windows, et un premier paquet pour Linux. La vitesse a été mesurée sur une seule machine, avec deux modèles MoE et un modèle dense.

## Ce que fait l'application

1. Vous choisissez un modèle GGUF (n'importe quelle partie d'un modèle fractionné), vos usages et un objectif entre vitesse et contexte.
2. GartyMoE calcule la mémoire, relève les experts utilisés, puis lance le serveur avec quelques réglages et les mesure.
3. Un graphique montre les meilleurs compromis. Un clic lance le serveur, avec une API compatible OpenAI et la page web de llama.cpp, ou enregistre un fichier `.bat`.

L'interface est en français ou en anglais : elle suit la langue du système, et un bouton permet d'en changer.

L'application peut aussi apprendre de vos propres sessions, uniquement sur votre machine et seulement si vous le demandez.

## Résultats

RTX 5060 Ti 16 Go, RTX 3060 12 Go (PCIe 3.0 x2), Ryzen 7 5800X, 32 Go de RAM, Windows 11. Cinq prompts courts de 512 tokens générés, absents du profilage.

**Qwen4 35B A3B** (`qwen4exp`) en IQ4_XS, cache KV en Q8_0, MTP à 2 tokens :

| Contexte | | llama.cpp réglé à la main | GartyMoE | Durée d'une passe |
|---:|---|---:|---:|---:|
| 393 216 | vitesse | 51,9 t/s | **75,1 t/s** | |
| | une passe | 40,5 ms | **32,1 ms** | **1,26 fois plus rapide** |
| 1 048 576 | vitesse | 19,3 t/s | **37,3 t/s** | |
| | une passe | 110,0 ms | **58,0 ms** | **1,90 fois plus rapide** |

**Gemma 4 26B A4B** (`gemma4`) en Q8_0, cache KV en Q8_0, sans MTP :

| Contexte | llama.cpp réglé à la main | GartyMoE | |
|---:|---:|---:|---:|
| 262 144 | 37,6 t/s | **51,8 t/s** | **1,38 fois plus rapide** |

**Modèle dense, Qwen3.8 27B** (`qwen35`) en Q4_K_M, cache KV en Q8_0, contexte de 172 032 tokens, médiane de deux séries alternées :

| | llama.cpp automatique | GartyMoE | |
|---|---:|---:|---:|
| Génération | 16,9 t/s | **33,5 t/s** | **2,0 fois plus rapide** |
| Lecture d'environ 4 000 tokens | 746 t/s | **914 t/s** | 1,2 fois plus rapide |

L'essentiel du gain vient du MTP de ce modèle, que llama.cpp n'active pas tout seul. Un modèle dense sans MTP gagnera moins, et peut-être rien.

**Lecture d'un prompt de 16 384 tokens** (depuis la 0.1.11 ; médiane de trois séries alternées) :

| | GartyMoE 0.1.5 | GartyMoE 0.1.11 | llama.cpp réglé pour lire vite |
|---|---:|---:|---:|
| Qwen4, contexte 393 216 | 403 t/s | **669 t/s** | 620 t/s |
| Gemma 4, contexte 262 144 | 416 t/s | **770 t/s** | 793 t/s |
| Génération qui suit, Qwen4 | 69,5 t/s | 62,5 t/s | 50,8 t/s |
| Génération qui suit, Gemma 4 | 48,4 t/s | 49,4 t/s | 31,7 t/s |

La colonne 0.1.5 vient d'autres séries du même jour. La lecture rapide coûte un peu sur les questions courtes : la génération était environ 2 % plus lente à 393 216 tokens et 7 % à 1 048 576. Les deux premiers tableaux ont été mesurés avant elle.

Avec le MTP, la durée d'une passe est la comparaison juste : les textes diffèrent, donc le MTP n'accepte pas le même nombre de tokens. Le contexte est réservé mais pas rempli ; un contexte plein est plus lent dans les deux cas. « llama.cpp » est le même programme sans les options de GartyMoE. Méthode, autres réglages et limites : [benchmarks/README.md](benchmarks/README.md) (en anglais).

## Installation

### Windows

Il faut Windows 10 ou 11 (64 bits), une NVIDIA GeForce GTX 16, RTX 20 ou plus récente, un pilote 580 ou plus récent et un processeur avec AVX2.

**Installateur :** téléchargez le fichier qui finit par `-setup.exe` depuis la [page Releases](../../releases) et lancez-le. Il ne demande pas de droits administrateur et ajoute GartyMoE au menu Démarrer.

**Version portable :** téléchargez l'archive `.zip`, extrayez **tout** son contenu, par exemple dans `D:\GartyMoE`, puis lancez `GartyMoE.exe`.

Le SHA-256 des deux fichiers est sur la même page.

Il n'y a rien à compiler, et ni Python ni CUDA à installer. Les fichiers ne sont pas signés : Windows peut afficher un avertissement. Pour supprimer GartyMoE, passez par les paramètres de Windows si vous l'avez installé : il demande avant d'effacer vos profils et vos résultats. Pour la version portable, effacez son dossier, ainsi que `%LOCALAPPDATA%\GartyMoE` pour vos profils et vos résultats. Vos modèles ne sont jamais effacés.

### Linux

Il faut Ubuntu 22.04, Debian 12 ou plus récent (64 bits, glibc 2.35), une NVIDIA GeForce GTX 10 ou plus récente, un pilote 570 ou plus récent et un processeur avec AVX2.

Téléchargez le fichier `.AppImage` depuis la [page Releases](../../releases), autorisez son exécution dans ses propriétés (ou `chmod +x`), puis ouvrez-le. La première fois, il copie GartyMoE dans `~/.local/share/gartymoe-app` et l'ajoute au menu : le fichier AppImage peut ensuite être supprimé. Pour mettre à jour, ouvrez le nouveau fichier AppImage. Pour supprimer GartyMoE, faites un clic droit dessus dans le menu, « Désinstaller GartyMoE », ou lancez `~/.local/share/gartymoe-app/gartymoe remove`.

S'il ne s'ouvre pas, lancez-le depuis un terminal avec `--appimage-extract-and-run` : certains systèmes n'ont pas FUSE.

### Sources

`pip install .`, compilez le moteur ([engine/README.md](engine/README.md)), puis `gartymoe ui`. `gartymoe --help` liste les commandes.

## Modèles

| | |
|---|---|
| Mesuré avec un vrai modèle | `qwen4exp`, `gemma4` (sans MTP) |
| Calculs vérifiés sur de petits modèles générés, vitesse non mesurée | 71 autres architectures MoE, dont `qwen3moe`, `deepseek2`, `glm4moe`, `gpt-oss`, `llama4`, `nemotron_h_moe` |
| Modèles denses, sans experts | tous ceux que llama.cpp sait lire ; seuls `qwen35` et `llama` ont été essayés |
| Refusés avec une explication | les autres architectures MoE, les modèles de vision seuls ou de recherche (embeddings) |

GartyMoE est utile quand le modèle ne tient pas entièrement sur une carte. S'il tient sur une seule carte, utilisez directement llama.cpp.

Un modèle dense se sert de toutes ses parties pour chaque token : il n'y a aucun expert à placer. GartyMoE choisit alors le nombre de couches sur chaque carte, la taille de micro-lot et le nombre de tokens du MTP, puis mesure. L'observation et l'apprentissage ne servent pas.

## Un autre PC comme télécommande

Sur le PC qui a les cartes graphiques, ouvrez l'onglet « À distance » et cochez « Autoriser le contrôle de ce PC » : un code s'affiche. Sur l'autre PC, Windows ou Linux, avec ou sans carte graphique, cliquez sur « Chercher sur mon réseau » dans le même onglet et tapez le code. Une seule fois suffit. Vous pouvez ensuite surveiller le PC, voir les experts s'allumer, lancer un modèle déjà réglé là-bas et l'arrêter. GartyMoE doit rester ouvert sur le premier PC : cochez « Ouvrir avec Windows » pour l'ouvrir dans la barre des tâches dès que votre session Windows s'ouvre. Par un VPN vers chez vous, cochez-y aussi « Autoriser aussi mon VPN », et écrivez l'adresse du premier PC au lieu de chercher.

Un PC associé ne peut rien faire d'autre : il choisit dans la liste et n'envoie jamais de chemin ni de commande. Ses ordres sont signés, mais les échanges ne sont pas chiffrés : réseau local de confiance uniquement.

## Limites

- Un placement fait pour un usage peut être plus lent pour un autre.
- Un expert calculé par le processeur n'arrondit pas comme une carte graphique : le texte généré peut différer. L'écart était le même qu'avec une autre taille de micro-lot.
- Un très grand contexte demande beaucoup de mémoire vive : environ 17 Gio pour un million de tokens avec le modèle ci-dessus.
- Un agent sur une autre machine : choisissez « Réseau local » avant de lancer le serveur, puis donnez à l'agent l'adresse et la clé affichées dans la fenêtre. La clé peut être désactivée : tous les appareils du réseau peuvent alors utiliser le modèle. La première fois, Windows demande d'autoriser une règle de son pare-feu nommée `GartyMoE` : seulement ce port, seulement le réseau local, seulement sur un réseau déclaré privé. Supprimez cette règle si vous retirez GartyMoE. Ce n'est pas chiffré : réseau local de confiance uniquement.
- Une carte distante (RPC) ne fonctionne qu'avec `qwen4exp`, et son protocole n'est pas chiffré : réseau local de confiance uniquement.
- Linux : l'application a été ouverte dans WSL et sur un vrai PC sous Arch Linux, sans carte graphique, comme télécommande d'un PC Windows. Le moteur n'y a jamais tourné avec une carte graphique.
- Rien n'a été essayé avec une carte d'une autre marque que NVIDIA.

## Vie privée

GartyMoE n'envoie rien sur Internet. Seuls une carte distante ou un autre PC que vous associez reçoivent des données, sur votre réseau local. L'apprentissage est désactivé par défaut, lit les fichiers que vous choisissez, n'exécute jamais un outil d'une session importée et ne garde que des numéros d'experts, jamais le texte. Voir [SECURITY.md](SECURITY.md).

## Crédits

Le moteur est [llama.cpp](https://github.com/ggml-org/llama.cpp) avec un correctif. GartyMoE est un projet indépendant, non approuvé par ggml-org. Licence MIT, autres licences dans [THIRD-PARTY.md](THIRD-PARTY.md).
