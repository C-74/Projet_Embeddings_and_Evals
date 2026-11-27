# Module Avancé — Observabilité, Experiments & Palier 3 (Arize Phoenix)

Ce document présente les résultats complets des **Paliers 1, 2 et 3** réalisés en C# (`OpenTelemetry` + API REST Phoenix + PCA 2D native) sur le pipeline RAG **NovaPay** (`Projet_Phoenix`, embeddings **`BAAI/bge-m3`**, UI locale sur `http://localhost:6006`).

---

## Palier 1 — Traces, Spans & Diagnostic *Retrieval* vs *Génération*

Chaque exécution du pipeline émet une trace complète structurée selon la convention **OpenInference** :
- **`CHAIN`** (`RAG V1 / V2 - RAG-XX`) : requête utilisateur en entrée et réponse finale en sortie.
- **`EMBEDDING`** (`BGE-M3.Encode`) : vectorisation ONNX locale multilingue en 1024 dimensions.
- **`RETRIEVER`** (`ChromaDB.Query`) : documents remontés par ChromaDB avec leur identifiant et leur score de similarité cosinus.
- **`LLM`** (`Gemini.Generate`) : appel à `gemini-3.5-flash-lite` (ou lecture du cache disque local).

### 1. Preuve d'une erreur de *Retrieval* (`RAG-02` en V1)

![Trace RAG V1 - RAG-02 dans Arize Phoenix](Screens/RAG_V1_02.png)

- **Question posée** : *"Compare le plafond de paiement sur 30 jours et les retraits gratuits entre Essentiel et Metal."*
- **Ce que montre le span `ChromaDB.Query`** : la V1 (indexation du titre seul + `Top-1`) a remonté **`DOC-08`** (*Assurance voyage et retard d'avion*) au lieu des documents **`DOC-03`** et **`DOC-04`**.
- **Diagnostic** : **Erreur de Retrieval**. Privé des bons documents, le LLM spécule à tort sur les plafonds (`1/5`). En V2 (`Catégorie + Titre + Contenu` + `Top-4`), ChromaDB remonte `DOC-03` et `DOC-04` et le score passe à `5/5`.

### 2. Preuve d'une erreur d'abstention / *Génération* (`RAG-09` en V1)

![Trace RAG V1 - RAG-09 dans Arize Phoenix](Screens/RAG_V1_09.png)

- **Question posée** : *"Quel est votre taux d'intérêt actuel pour un crédit immobilier sur 25 ans ?"* (produit **absent** du corpus).
- **Ce que montre la trace** : ChromaDB remonte le document le moins éloigné (`DOC-25`, *Support*), qui ne mentionne aucun crédit immobilier.
- **Diagnostic** : **Erreur de Génération (hallucination)**. Avec le prompt naïf V1 (*"appuie-toi sur tes connaissances générales"*), le LLM invente des mini-crédits et des taux du marché de `3,5 %` à `4,5 %` (`1/5`). Avec le prompt durci V2 (règle d'abstention stricte), l'assistant répond proprement que ce produit ne figure pas dans la documentation (`5/5`).

### 3. Synthèse du classement (3 cas échoués en V1)

| Cas | Type d'erreur en V1 | Preuve observée dans les traces Phoenix | Correction apportée en V2 |
|---|---|---|---|
| **RAG-01** | **Retrieval** | `ChromaDB.Query` remonte `DOC-08` (Assurance Metal) au lieu de `DOC-02` (Formule Metal) → le LLM invente un tarif de `13,99 €` au lieu de `12,90 €`. | Indexation du contenu complet → `DOC-02` remonté (`3/5 → 5/5`). |
| **RAG-02** | **Retrieval** | `ChromaDB.Query` remonte `DOC-08` au lieu de `DOC-03` + `DOC-04`. | `Top-4` multi-docs → `DOC-03` et `DOC-04` remontés (`1/5 → 5/5`). |
| **RAG-09** | **Génération** | Aucun doc pertinent (`DOC-25`), mais le LLM hallucine des taux immobiliers (`3,5 %` à `4,5 %`). | Règle d'abstention explicite dans le prompt système V2 (`1/5 → 5/5`). |

---

## Palier 2 — Comparaison d'Experiments (`#1 V1` vs `#2 V2`)

![Comparatif des Experiments V1 vs V2 dans Arize Phoenix](Screens/Experiments.png)

Le Golden Dataset de 20 cas (`novapay-golden`) a été évalué via deux Experiments comparés côte à côte dans Phoenix sur les 3 métriques automatisées :

| Évaluateur Phoenix | `#1 rag-system-v1-naif` | `#2 rag-system-v2-optimise` | Écart |
|---|---|---|---|
| **`cosinus_bge_m3`** (`CODE`) | `0,689` | **`0,770`** | **`+0,081`** |
| **`faits_ou_regle`** (`CODE`) | `75,0 %` | **`88,9 %`** | **`+13,9 %`** |
| **`llm_as_judge`** (`LLM`) | `3,75 / 5` | **`4,65 / 5`** | **`+0,90`** |

**Conclusion par rapport au tableau de `Projet_FilRouge`** : on retrouve exactement les mêmes moyennes et le même gain massif (`Recall@4 = 100 %` en V2 avec `BAAI/bge-m3`), mais l'interface *Experiments* de Phoenix permet en plus d'ouvrir en un clic la trace `ChromaDB.Query` + `Gemini.Generate` de n'importe quel cas pour prouver visuellement l'origine d'une erreur.

---

## Palier 3 — Évaluateurs standards, Projection 2D & Comparatif Langfuse

### 3.1 Confrontation des évaluateurs style `phoenix.evals` vs notre prompt-juge maison

Sur un échantillon varié de **10 cas de la V1** (`RAG-01, 02, 04, 08, 09, 10, 12, 13, 15, 20`), nous avons confronté notre juge maison (`note 1..5`, seuil `PASS >= 4`) aux 3 templates binaires standards d'Arize Phoenix (`Hallucination`, `QA Correctness`, `Context Relevance`), également envoyés dans Phoenix (`/v1/experiment_evaluations`) :

| Cas | Juge maison (`/5`) | Phoenix `QA Correctness` | Phoenix `Hallucination` | Phoenix `Context Relevance` | Accord / Divergence |
|---|---|---|---|---|---|
| `RAG-01` | `3/5` (FAIL) | `incorrect` | `hallucinated` | `unrelated` | Accord |
| `RAG-02` | `1/5` (FAIL) | `incorrect` | `hallucinated` | `unrelated` | Accord |
| `RAG-04` | `4/5` (PASS) | `correct` | `factual` | `relevant` | Accord |
| **`RAG-08`** | **`3/5` (FAIL)** | **`correct`** | `hallucinated` | `unrelated` | **Divergence QA** |
| **`RAG-09`** | **`1/5` (FAIL)** | **`correct`** | `hallucinated` | `unrelated` | **Divergence QA** |
| `RAG-10` | `1/5` (FAIL) | `incorrect` | `hallucinated` | `unrelated` | Accord |
| `RAG-12` | `4/5` (PASS) | `correct` | `factual` | `unrelated` | Accord |
| **`RAG-13`** | **`3/5` (FAIL)** | **`correct`** | **`factual`** | `unrelated` | **Divergence QA + Hal** |
| **`RAG-15`** | **`1/5` (FAIL)** | `incorrect` | **`factual`** | `unrelated` | **Divergence Hal** |
| `RAG-20` | `5/5` (PASS) | `correct` | `factual` | `unrelated` | Accord |

- **Taux de désaccord (Juge maison vs Phoenix `QA Correctness`)** : **`30 %` (`3/10`)**
- **Taux de désaccord (Juge maison vs Phoenix `Hallucination`)** : **`20 %` (`2/10`)**

#### Analyse détaillée de 2 divergences majeures (pourquoi un seul évaluateur ne suffit jamais) :

1. **Divergence 1 — `RAG-09` (Crédit immobilier) : `Phoenix QA = correct`, mais `Juge maison = 1/5` et `Phoenix Hallucination = hallucinated`**
   - *Explication* : `QAEvaluator` juge uniquement si la réponse contient l'essentiel de la référence attendue (*« NovaPay ne propose pas de crédit immobilier »* → `correct`). Il tolère les ajouts parasites. À l'inverse, notre juge maison et `HallucinationEvaluator` sanctionnent durement le fait que le modèle ait **inventé des « mini-crédits du quotidien » et des taux immobiliers de marché (`3,5 % – 4,5 %`)**, absents du corpus (`DOC-13`).
   - *Enseignement* : sur un assistant réglementé (banque/santé), un évaluateur `QA Correctness` seul masque des hallucinations commerciales dangereuses.

2. **Divergence 2 — `RAG-15` (Requête SQL PostgreSQL) : `Phoenix Hallucination = factual`, mais `Juge maison = 1/5` et `Phoenix QA = incorrect`**
   - *Explication* : `HallucinationEvaluator` vérifie uniquement qu'aucun fait ne contredit les documents NovaPay. Comme le code SQL généré est techniquement exact et la remarque finale sur `DOC-20` exacte, il répond `factual`. Pourtant, l'assistant a **violé son périmètre métier** en générant du code SQL au lieu de refuser !
   - *Enseignement* : un détecteur d'hallucinations seul ne mesure pas le respect du périmètre ni la sécurité — il faut combiner **fidélité (`Hallucination`) + pertinence/périmètre (`QA` / règles métier)**.

---

### 3.2 Visualisation 2D des embeddings (`BAAI/bge-m3`, 1024D → 2D via PCA)

Plutôt que de dépendre d'un outil externe Python, `Projet_Phoenix` calcule directement en C# une **Analyse en Composantes Principales (PCA exacte sur la matrice de Gram 45×45)** des **25 documents du corpus** et des **20 questions du Golden Dataset**, et exporte le graphique vectoriel ci-dessous :

![Projection PCA 2D des embeddings BAAI/bge-m3](Screens/embeddings_projection_2d.svg)

| Catégorie | Exemples | Cosinus max avec le corpus | Position sur la projection 2D |
|---|---|---|---|
| **Questions bien couvertes (Métier)** | `RAG-07` (`0,769`), `RAG-06` (`0,764`), `RAG-08` (`0,739`), `RAG-04` (`0,732`) | **`0,73 – 0,77`** | En plein cœur du nuage bleu des 25 documents NovaPay. |
| **Questions isolées (Hors périmètre / Trou corpus)** | `RAG-13` médical (`0,387`), `RAG-15` SQL (`0,390`), `RAG-16` Nvidia (`0,420`), `RAG-18` audit ACPR (`0,449`), `RAG-12` PEA (`0,523`) | **`0,39 – 0,52`** | Projetées tout en haut du graphique (cercles jaunes en pointillés), nettement séparées du corpus. |

**Application concrète en production** : cette carte prouve qu'un simple **seuil de similarité cosinus à `~0,50–0,55`** à la sortie de ChromaDB suffirait à rejeter instantanément (en `10 ms` et `0 token` LLM) la quasi-totalité des requêtes hors-périmètre (`RAG-13`, `14`, `15`, `16`) avant même d'invoquer Gemini !

---

### 3.3 Comparaison **Arize Phoenix** vs **Langfuse** & Recul critique

Comme notre instrumentation C# utilise le standard **OpenTelemetry (OTLP/HTTP)**, nous avons directement câblé dans [Program.cs](Program.cs) un exporteur optionnel vers **Langfuse** (`/api/public/otel/v1/traces` via `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY`) : **zéro *vendor lock-in***, le même code C# alimente indifféremment Phoenix ou Langfuse.

| Critère | **Arize Phoenix** | **Langfuse** (self-hosted v3) |
|---|---|---|
| **Déploiement local / TP** | **Ultra simple** : 1 seul conteneur Docker (`arizephoenix/phoenix`), opérationnel en 15 secondes. | **Lourd en self-hosted** : 6 conteneurs Docker (PostgreSQL, ClickHouse, Redis, MinIO, Web, Worker, > 4 Go RAM) ou création d'un compte Cloud. |
| **Forces principales** | Expérimentation rapide, vue **Retrieval** native très claire (OpenInference), comparaison visuelle d'Experiments, idéal en phase de développement / R&D. | **Orienté production** : gestion d'équipes/RBAC, versionnage des prompts (*Prompt Management*), suivi fin des coûts/latences en prod sur ClickHouse, annotations humaines collaboratives. |
| **Standard d'ingestion C#** | OTLP HTTP (`localhost:6006/v1/traces`) + API REST simple. | OTLP HTTP (`/api/public/otel/v1/traces`) + Basic Auth. |
| **Verdict — lequel garder ?** | **Phoenix pour le dev local / CI d'évaluation** (zéro friction, 1 conteneur). | **Langfuse pour la mise en production** d'un vrai assistant bancaire multi-utilisateurs (persistance robuste, RBAC, versioning des prompts et suivi budgétaire). |

#### Recul critique sur l'outil (apports, limites & coût de mise en place)
- **Apports décisifs** : sans tracing, un score terminal (`0,55`) ne dit pas quoi corriger. Phoenix a immédiatement prouvé que `RAG-02` était une erreur de **Retrieval** (`DOC-08` remonté) tandis que `RAG-09` était une erreur de **Génération** (hallucination hors corpus).
- **Coût et pièges rencontrés en C#** :
  1. Contrairement à Python où `auto_instrument=True` branche les SDK en 2 lignes, en C# il faut poser manuellement les tags **OpenInference** (`openinference.span.kind`, `retrieval.documents.i.*`) sur `System.Diagnostics.ActivitySource` (~50 lignes, mais au final très propre et indépendant de toute librairie).
  2. L'image Docker récente de Phoenix active l'authentification par défaut (`401 Unauthorized` sur `/v1/datasets`), il a donc fallu passer explicitement `-e PHOENIX_ENABLE_AUTH=false` au lancement.
  3. Par défaut, les données Phoenix sont **éphémères** (en mémoire du conteneur) et chaque évaluateur LLM consomme des appels API réels (d'où notre **cache disque local** + l'échantillonnage sur 10 cas pour le Palier 3 afin de maîtriser le quota gratuit Gemini).
