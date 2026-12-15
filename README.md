# Embeddings & Evals en C# (.NET 10)

Solution complète découpée en **4 projets exécutables** couvrant l'intégralité du module (tronc commun + bonus Arize Phoenix) :
1. **`Projet_Embedding`** — Partie 1 : Embeddings multilingues locaux (`BAAI/bge-m3` via ONNX INT8), similarité cosinus (`TensorPrimitives`), phrases pièges et recherche sémantique ChromaDB vs mots-clés sur 20 FAQ.
2. **`Projet_Evals`** — Partie 2 : Golden Dataset de 15 cas (simples, hors périmètre, injections de prompt), 4 familles de métriques (Exact/F1, Cosinus + citation, Règle métier, `LLM-as-Judge`), mesure de variance sur 5 runs et comparaison de 2 prompts système.
3. **`Projet_FilRouge`** — Rendu final : Assistant support RAG **NovaPay** sur un corpus de **25 documents** indexés dans ChromaDB, évalué automatiquement sur **20 cas** avec rapport comparatif complet **Système V1 vs Système V2**.
4. **`Projet_Phoenix`** — Module avancé (**Paliers 1, 2 & 3**) : Instrumentation OpenTelemetry / OpenInference (compatible **Arize Phoenix** et **Langfuse**), comparaison d'Experiments, confrontation des évaluateurs Phoenix vs juge maison et projection PCA 2D vectorielle des embeddings (`BAAI/bge-m3`).

---

## Prérequis & Lancement rapide (Reproductibilité)

### 1. Démarrer ChromaDB et Arize Phoenix (Docker)
```powershell
docker run -d --name chromadb -p 8000:8000 chromadb/chroma
docker run -d --name phoenix -p 6006:6006 -p 4317:4317 -e PHOENIX_ENABLE_AUTH=false arizephoenix/phoenix:latest
```

### 2. Configurer la clé API Gemini (pour les Parties 2 et Fil Rouge)
```powershell
$env:GEMINI_API_KEY = "VOTRE_CLE_API_GEMINI"
```
*(Modèle par défaut : `gemini-3.5-flash-lite`, modifiable via `$env:GEMINI_MODEL`).*

> **Note :** Au premier lancement, le modèle ONNX multilingue `BAAI/bge-m3` (~542 Mo, quantifié INT8) est téléchargé automatiquement dans `models/bge-m3/` (ignoré par Git). Les réponses LLM sont également mises en cache dans `models/eval_cache.json` pour éviter de consommer le quota gratuit lors des réexécutions (ajoutez `-- --refresh` pour forcer de nouveaux appels API).

### 3. Exécuter chaque projet
```powershell
# Partie 1 — Embeddings & Recherche vectorielle ChromaDB
dotnet run --project Projet_Embedding

# Partie 2 — Évaluations LLM, Variance du juge & Comparatif Prompts
dotnet run --project Projet_Evals

# Projet Fil Rouge — Assistant RAG NovaPay (25 docs / 20 cas) & Rapport Avant/Après
dotnet run --project Projet_FilRouge

# Mode démo live interactif (compare V1 vs V2 sur n'importe quelle question en direct)
dotnet run --project Projet_FilRouge -- --chat

# Module avancé — Traces OpenTelemetry & Experiments dans Arize Phoenix (http://localhost:6006)
dotnet run --project Projet_Phoenix
```

---

## Rapports générés automatiquement
- Partie 2 : [`Projet_Evals/resultats_evals.md`](Projet_Evals/resultats_evals.md)
- Projet Fil Rouge : [`Projet_FilRouge/rapport_comparatif_rag.md`](Projet_FilRouge/rapport_comparatif_rag.md)
- Module avancé Phoenix (avec captures) : [`Projet_Phoenix/rapport_phoenix.md`](Projet_Phoenix/rapport_phoenix.md)

