# Module Avancé — Observabilité & Experiments avec Arize Phoenix

Ce document présente les résultats des **Paliers 1 et 2** réalisés en C# (OpenTelemetry + API REST Phoenix) sur le pipeline RAG **NovaPay** (`Projet_Phoenix`, embeddings **`BAAI/bge-m3`**, UI locale sur `http://localhost:6006`).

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

Le Golden Dataset de 20 cas (`novapay-golden-152402`) a été évalué via deux Experiments comparés côte à côte dans Phoenix sur les 3 métriques automatisées :

| Évaluateur Phoenix | `#1 rag-system-v1-naif` | `#2 rag-system-v2-optimise` | Écart |
|---|---|---|---|
| **`cosinus_bge_m3`** (`CODE`) | `0,689` | **`0,770`** | **`+0,081`** |
| **`faits_ou_regle`** (`CODE`) | `75,0 %` | **`88,9 %`** | **`+13,9 %`** |
| **`llm_as_judge`** (`LLM`) | `3,75 / 5` | **`4,65 / 5`** | **`+0,90`** |

**Conclusion par rapport au tableau de `Projet_FilRouge`** : on retrouve exactement les mêmes moyennes et le même gain massif (`Recall@4 = 100 %` en V2 avec `BAAI/bge-m3`), mais l'interface *Experiments* de Phoenix permet en plus d'ouvrir en un clic la trace `ChromaDB.Query` + `Gemini.Generate` de n'importe quel cas pour prouver visuellement l'origine d'une erreur.
