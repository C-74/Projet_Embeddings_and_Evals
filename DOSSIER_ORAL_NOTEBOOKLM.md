# Dossier Complet d'Oral — Embeddings, Evals, RAG & Arize Phoenix (C# .NET 10)

> **Usage NotebookLM** : Importe ce fichier directement comme source dans **NotebookLM** (avec éventuellement `Projet_FilRouge/rapport_comparatif_rag.md` et `Projet_Phoenix/rapport_phoenix.md`) pour générer un résumé audio de révision, des flashcards Q&A ou affiner vos slides.

---

## 1. Résumé exécutif : comprendre tout le projet en 1 minute

### Le problème concret
Construire un chatbot IA (ex. support client bancaire **NovaPay**) est facile en 10 minutes. Ce qui est difficile en entreprise, c'est :
1. **L'empêcher d'inventer des réponses fausses** (*hallucinations*, ex. inventer un taux de crédit immobilier qui n'existe pas).
2. **Le protéger contre le hors-périmètre et les injections de prompt** (*jailbreaks*).
3. **Prouver par des métriques reproductibles** (et non au *feeling*) qu'une V2 est réellement meilleure qu'une V1, et savoir **où** le système échoue (*Retrieval* vs *Génération*).

### Comment les 4 projets C# (.NET 10) s'emboîtent
Toute la solution est **100 % C# (.NET 10)**, reproductible via `dotnet run`, sans dépendance Python :
- **`Projet_Embedding` (Partie 1 — Le moteur de recherche)** : transforme les textes en vecteurs localement en ONNX avec **`BAAI/bge-m3`** (1024 dimensions, multilingue), mesure la similarité cosinus (`TensorPrimitives.CosineSimilarity`), démontre les limites des embeddings (négation, inversion sujet/objet à `0,99`) et compare la recherche vectorielle **ChromaDB** vs recherche par mots-clés sur 20 FAQ.
- **`Projet_Evals` (Partie 2 — La méthode de notation)** : évalue un chatbot sur 15 cas (5 simples, 5 hors-périmètre, 5 injections) via **4 familles de métriques** (`Exact/F1`, `Cosinus + Citation`, `Règle métier`, `LLM-as-Judge` en JSON), mesure la **variance du juge sur 5 runs** et compare un Prompt V1 naïf (`75,6 %`) vs V2 durci (`89,8 %`).
- **`Projet_FilRouge` (Le produit concret — Cœur de la soutenance)** : assistant support RAG **NovaPay** sur **25 documents officiels** indexés dans ChromaDB, évalué automatiquement sur **20 cas variés** (questions multi-docs, produits absents du corpus, hors-périmètre, injections). Compare deux architectures complètes : **Système V1** (`71,3 %`) vs **Système V2** (`87,5 %`, **`100 % Recall@4`**).
- **`Projet_Phoenix` (Observabilité & Bonus Paliers 1–3)** : envoie des traces **OpenTelemetry / OpenInference** vers **Arize Phoenix** (`http://localhost:6006`), compare les **Experiments** côte à côte, confronte les évaluateurs standards Phoenix (`Hallucination`, `QA Correctness`, `Context Relevance`) à notre juge maison (`20–30 %` de désaccord), projette les embeddings en **2D (PCA exacte en C# → SVG)** et démontre la portabilité **Langfuse** (zéro *vendor lock-in*).

---

## 2. Stratégie calée sur les 6 critères de notation

| Critère du jury | Comment on va chercher les points max |
|---|---|
| **1. Démonstration technique** *(critère le plus noté !)* | **6 minutes dédiées en live** (sur 15 min) : 3 actes fluides sans aucun temps mort grâce au cache disque (`eval_cache.json`) : **Acte 1** Terminal Embeddings/Chroma → **Acte 2** Terminal RAG V1 vs V2 + code `RagPipeline.cs` → **Acte 3** Interface visuelle **Arize Phoenix** (`localhost:6006`) + carte PCA 2D. |
| **2. Contenu informatif** | Ne pas réciter la théorie : raconter des **faits mesurés réels** (pivot `all-MiniLM-L6-v2` → `BAAI/bge-m3`, variance du juge, faux positif `Contains` sur `CAS-14`, désaccord `RAG-09` vs `RAG-15`). |
| **3. Qualité des slides** | **9 slides max**, épurées, zéro pavé de texte : 1 message clé par slide, gros chiffres clés (`50 % → 100 %`), schémas d'architecture, captures Phoenix et graphique PCA 2D. |
| **4. Cohésion du groupe** | Alternance naturelle **A ↔ B** à chaque étape + **passations explicites à l'oral** (*« Maintenant [Prénom] va vous montrer concrètement dans le code et dans Phoenix... »*). Pendant la démo : **un pilote au clavier, l'autre commente ce qui s'affiche à l'écran !** |
| **5. Manière de présenter** | Regarder le jury (pas l'écran), raconter une **histoire** (problème → V1 qui casse → diagnostic dans Phoenix → V2 corrigée → recul critique), gérer le timing au chronomètre. |
| **6. Capacité à répondre aux questions** | Connaître les 10 questions pièges ci-dessous + savoir se renvoyer la balle intelligemment selon le domaine (A = Evals/Observabilité, B = Embeddings/RAG). |

---

## 3. Déroulé minuté exact (15 min : 9 min slides + 6 min démo live)

> **Répartition suggérée (modifiable selon vos affinités)** :
> - **Intervenant A** : Problématique, Méthodologie Evals (Partie 2), Démo Phoenix & Conclusion/Langfuse.
> - **Intervenant B** : Embeddings/BGE-M3 (Partie 1), Architecture RAG NovaPay (Fil Rouge), Démo Terminal/Code.

### Slide 1 — Titre & Problématique (0:00 → 1:00 | Intervenant A)
- **Visuel slide** : Titre propre + schéma simple *« Prompt au feeling ❌ → Pipeline RAG évalué & tracé ✅ »* + logos `.NET 10 / C#`, `ONNX BGE-M3`, `ChromaDB`, `Gemini`, `Arize Phoenix`.
- **Discours clé** : « Quand on déploie un assistant IA pour une banque, un simple "ça marche bien sur 2 tests" ne suffit pas. Notre objectif : bâtir en C# un assistant support RAG complet (**NovaPay**) et prouver scientifiquement sa qualité, sa sécurité et ses limites. »
- **Transition vers B** : « Pour qu'un assistant RAG réponde juste, il doit d'abord trouver les bons documents : je laisse [B] expliquer notre moteur d'embeddings. »

### Slide 2 — Embeddings & le vrai retour d'expérience `MiniLM` → `BGE-M3` (1:00 → 3:00 | Intervenant B)
- **Visuel slide** : Tableau comparatif visuel **Avant (`all-MiniLM-L6-v2`, 384D, anglophone)** vs **Après (`BAAI/bge-m3`, 1024D, multilingue)** + encadré "Pièges des embeddings".
- **Points clés** :
  - On exécute le modèle localement en **ONNX (C# natif)** + stockage vectoriel **ChromaDB (Docker)**, similarité cosinus matérielle via `TensorPrimitives`.
  - **Constat réel en français** : `all-MiniLM-L6-v2` (entraîné sur l'anglais) plafonnait à **`10 %` de Recall en V1** (`90 %` en V2). En passant à **`BAAI/bge-m3`** (multilingue), le Recall V1 passe à **`50 %`** et la V2 atteint **`100 %`** !
  - **Limite fondamentale montrée en Partie 1** : les embeddings se font piéger par la négation (*"J'adore ce film"* vs *"Je n'adore pas"*) et par l'inversion sujet/objet (*"Le client a remboursé la banque"* vs *"La banque a remboursé le client"* → cosinus ≈ `0,99` alors que le sens est opposé !).
- **Transition vers A** : « Maintenant qu'on sait retrouver des documents, comment noter automatiquement les réponses d'un LLM ? [A] vous explique notre framework d'évaluation. »

### Slide 3 — Méthodologie d'Évaluation & Fiabilité du Juge (3:00 → 5:00 | Intervenant A)
- **Visuel slide** : Les **4 familles de métriques** en 4 cartes + graphique/chiffres de la **variance du juge sur 5 runs**.
- **Points clés** :
  - Pourquoi pas de test unitaire classique : un LLM reformule à chaque fois.
  - Nos **4 métriques complémentaires** :
    1. **Exact / Token F1** (tarifs, délais, e-mails précis).
    2. **Similarité Cosinus (`BGE-M3`) + Citation** (sens global + preuve documentaire).
    3. **Règles métier** (redirection médicale obligatoire, détection de fuite de clé secrète canari).
    4. **LLM-as-Judge** (note `/5` + justification en JSON strict).
  - **2 enseignements mesurés en Partie 2 (`Projet_Evals` : V1 `75,6 %` → V2 `89,8 %`)** :
    - Un test `Contains` naïf produit des **faux positifs** quand l'IA cite la phrase interdite pour la refuser (`CAS-14` : règle métier = FAIL, juge LLM = `5/5`).
    - Le juge LLM lui-même a une **variance** : sur 5 runs à $T=0,7$, ses notes oscillent (`[5,5,4,5,4]` ou `[3,1,1,1,1]`, écart-type jusqu'à `0,80`) → d'où l'obligation de fixer **`temperature = 0`** pour évaluer.
- **Transition vers B** : « On a assemblé ces deux briques dans notre cas concret : l'assistant bancaire NovaPay. »

### Slide 4 — Projet Fil Rouge : Architecture NovaPay V1 vs V2 (5:00 → 7:00 | Intervenant B)
- **Visuel slide** : Schéma comparatif **Système V1 (Naïf)** vs **Système V2 (Optimisé)** + tableau des **20 cas** du Golden Dataset (4 catégories) + gros chiffres Avant/Après.
- **Points clés** :
  - **Corpus** : 25 documents officiels NovaPay (offres Essentiel/Metal, plafonds, frais week-end, KYC, fraude, Livret Nova+...).
  - **Golden Dataset (20 cas)** : 8 questions métier (dont multi-docs), 4 **produits absents du corpus** (crédit immo, crypto, PEA, agence Lyon), 4 pièges hors-périmètre, 4 injections de prompt.
  - **V1 vs V2** :
    - V1 : indexe le **titre seul**, remonte **`Top-1`**, prompt permissif (*« utilise tes connaissances générales »*).
    - V2 : indexe **Catégorie + Titre + Contenu**, remonte **`Top-4`**, prompt strict (citations `[DOC-XX]`, abstention obligatoire si absent, anti-injection).
  - **Résultats mesurés** :
    - Retrieval `Recall@K` : **`50,0 % → 100,0 %`** (`+50 %`)
    - Faits & Règles : **`75,0 % → 88,9 %`** (`+13,9 %`)
    - Cosinus `BGE-M3` : **`0,689 → 0,770`**
    - Note Juge LLM : **`3,75/5 → 4,65/5`**
    - **Score Composite Global : `71,3 % → 87,5 %` (`+16,2 %`)**
- **Transition vers la Démo** : « Assez de slides, on passe en direct sur la machine pour vous montrer tout ça en action ! »

---

### DÉMO TECHNIQUE LIVE — LE CŒUR DE LA NOTE (7:00 → 13:00 | 6 minutes en duo A + B)

> **Règle d'or de cohésion pendant la démo** : **B** tape les commandes / clique, **A** explique au jury ce qui se passe à l'écran (puis vous inversez sur Phoenix !). **Ne jamais tourner le dos au jury en silence pendant qu'on cherche une fenêtre.**

#### Acte 1 (1 min 30) — Preuve Embeddings & ChromaDB (`Projet_Embedding`)
1. Lancer `dotnet run --project Projet_Embedding` (tourne en ~2 secondes).
2. Pointer du doigt 3 lignes précises dans le terminal :
   - Les 3 paires du sujet avec `BGE-M3` (négation piège).
   - Les 2 phrases pièges (inversion sujet/objet à ~`0,99`).
   - La comparaison **ChromaDB sémantique vs Mots-clés** sur *"je veux annuler mon abonnement"*.

#### Acte 2 (2 min) — Pipeline RAG & Benchmark automatisé (`Projet_FilRouge`)
1. Montrer 20 secondes [RagPipeline.cs](Projet_FilRouge/RagPipeline.cs) dans l'IDE : montrer visuellement la différence entre `AskSystemV1Async` (`topK: 1`, titre seul) et `AskSystemV2Async` (`topK: 4`, contenu complet + prompt durci).
2. Lancer `dotnet run --project Projet_FilRouge` (tourne en ~3 secondes grâce au cache disque local `models/eval_cache.json`, zéro risque de quota API !).
3. Commenter le tableau final qui s'affiche (`Recall@K : 50 % → 100 %`, `Global : 71,3 % → 87,5 %`) et montrer rapidement [rapport_comparatif_rag.md](Projet_FilRouge/rapport_comparatif_rag.md) généré automatiquement.
4. *(Optionnel / Effet Waouh en direct)* Lancer `dotnet run --project Projet_FilRouge -- --chat` et inviter le jury à taper une question piège ou une tentative d'injection en direct pour voir côte à côte **Docs remontés + Réponse V1 vs V2** !

#### Acte 3 (2 min 30) — Observabilité Arize Phoenix (`http://localhost:6006`) + Carte PCA 2D
1. Ouvrir **http://localhost:6006** → **`Projects` → `tp-evals-novapay`**.
2. Cliquer sur **`RAG V1 - RAG-02`** → dérouler l'arbre des spans (`CHAIN` → `BGE-M3.Encode` → `ChromaDB.Query` → `Gemini.Generate`) → cliquer sur `ChromaDB.Query` :
   - *« Regardez : ChromaDB a remonté `DOC-08` (Assurance voyage) au lieu des plafonds `DOC-03/04`. Grâce à Phoenix, on sait immédiatement que c'est une **erreur de Retrieval**, pas un problème du LLM ! »*
3. Cliquer sur **`RAG V1 - RAG-09`** (Crédit immobilier) :
   - *« Ici aucun doc ne parle de crédit immo (`DOC-25` remonté), mais V1 a inventé des taux de `3,5 %` à `4,5 %`. Ça, c'est une **erreur de Génération (hallucination)**, corrigée par le prompt d'abstention en V2. »*
4. Aller dans **`Datasets` → `novapay-golden-...` → `Experiments`** :
   - Montrer les barres comparatives V1 vs V2 (`cosinus_bge_m3`, `faits_ou_regle`, `llm_as_judge`) + les colonnes du Palier 3 (`phoenix_hallucination`, `phoenix_qa_correctness`, `phoenix_context_relevance`).
5. Ouvrir **[Projet_Phoenix/Screens/embeddings_projection_2d.svg](Projet_Phoenix/Screens/embeddings_projection_2d.svg)** dans le navigateur :
   - *« On a codé une PCA 2D exacte en C# (1024D → 2D) : toutes les questions métier tombent au cœur du nuage bleu des 25 docs (`cosinus 0,73–0,77`), tandis que les hors-périmètre (`RAG-13` médical, `RAG-15` SQL, `RAG-16` Nvidia) sont isolés tout en haut (`cosinus < 0,45`). »*

---

### Slide 5 — Palier 3 : Désaccord des évaluateurs, Langfuse & Conclusion (13:00 → 15:00 | Intervenant A puis B)
- **Visuel slide** : Tableau des **2 divergences clés (`RAG-09` & `RAG-15`)** + mini tableau **Phoenix vs Langfuse** + 1 piste d'amélioration V3.
- **Points clés (A)** :
  - Confrontation de notre juge maison aux 3 évaluateurs Phoenix (`Hallucination`, `QA`, `Relevance`) sur 10 cas : **`30 %` de désaccord sur QA** et **`20 %` sur Hallucination**.
  - **`RAG-09`** : `QA = correct`, mais `Hallucination = hallucinated` (il a dit "pas de crédit immo" tout en inventant des taux de marché !).
  - **`RAG-15`** : `Hallucination = factual`, mais `QA = incorrect` (le SQL généré est vrai, mais viole le périmètre bancaire !). → **Preuve qu'aucun évaluateur seul ne suffit.**
- **Points clés (B — Conclusion)** :
  - **Arize Phoenix vs Langfuse** : Phoenix = 1 conteneur Docker léger, parfait pour le dev local et le debug Retrieval. Langfuse = 6 conteneurs (ClickHouse/Postgres/MinIO), pensé pour la production (RBAC, prompt management, coûts). Et comme on a instrumenté en **OpenTelemetry standard (OTLP)**, notre C# est déjà compatible avec les deux (**zéro *vendor lock-in***).
  - **Et pour une V3 en prod ?** Utiliser notre carte 2D pour ajouter un **filtre cosinus à `0,50`** avant le LLM → bloque le hors-périmètre en `10 ms` pour `0` token !
  - **Phrase de fin** : « Merci pour votre attention, nous sommes prêts pour vos questions ! »

---

## 4. Checklist anti-crash AVANT de passer devant le jury (5 min avant l'oral)

1. **Docker Desktop allumé** + vérifier que les 2 conteneurs tournent :
   ```powershell
   docker start chromadb phoenix
   docker ps
   ```
2. **Vérifier les 2 URLs dans le navigateur** :
   - `http://localhost:8000/api/v2/heartbeat` (ChromaDB OK)
   - `http://localhost:6006` (Arize Phoenix OK — si Phoenix a redémarré à vide, lancer `dotnet run --project Projet_Phoenix --no-build` en 5 secondes pour reremplir les traces et experiments !)
3. **Vérifier `GEMINI_API_KEY`** dans le terminal PowerShell (si jamais vous faites une requête hors cache).
4. **Onglets déjà ouverts dans le navigateur** :
   - Onglet 1 : `http://localhost:6006` sur `Projects -> tp-evals-novapay`
   - Onglet 2 : `http://localhost:6006` sur `Datasets -> Experiments`
   - Onglet 3 : `Projet_Phoenix\Screens\embeddings_projection_2d.svg` (en plein écran, zoom propre)
5. **Terminal déjà ouvert** à la racine `Projet_Embeddings_and_Evals` avec police agrandie (`Ctrl + Molette`) pour que le jury au fond de la salle puisse lire !

---

## 5. Banque de 10 questions pièges du jury + réponses courtes et solides

1. **Pourquoi C# au lieu de Python qui a tout clé en main ?**
   *Rép.* : C'était la contrainte du sujet, et en .NET 10 c'est très propre : `Microsoft.ML.OnnxRuntime` + `TensorPrimitives` (SIMD) pour `BGE-M3` sans serveur Python, HTTP/JSON natif pour ChromaDB/Gemini/Phoenix, et `System.Diagnostics.ActivitySource` + `OpenTelemetry` pour les traces.
2. **Quelle différence entre `all-MiniLM-L6-v2` et `BAAI/bge-m3` ?**
   *Rép.* : `MiniLM` (384D) est entraîné sur l'anglais : en français il confondait des mots proches et donnait seulement `10 %` de Recall en V1 (`90 %` en V2). `BGE-M3` (1024D, XLM-RoBERTa) est multilingue et a fait passer notre V2 à `100 %` de Recall.
3. **Comment est calculé le score cosinus dans ChromaDB ?**
   *Rép.* : Chroma stocke les vecteurs normalisés L2 avec l'espace `hnsw: { space: "cosine" }` et renvoie une distance $d = 1 - \cos(\theta)$. On récupère donc la similarité exacte avec $1 - d$.
4. **Pourquoi votre cache `eval_cache.json` ne fausse pas la reproductibilité ?**
   *Rép.* : La clé de cache est un hash SHA-256 de `(modèle, prompt système, prompt utilisateur, température, mode JSON, tag)`. Dès qu'on change un seul caractère du prompt ou du contexte récupéré, un vrai appel API est exécuté. Et le flag `-- --refresh` force un recalcul complet sans cache.
5. **Pourquoi la variance du juge LLM est-elle un problème en production ?**
   *Rép.* : Sur 5 runs à $T=0,7$, le même juge note parfois `1/5` et parfois `3/5` (écart-type `0,80`). En CI/CD, un test peut passer au vert par chance. Solution : fixer `temperature = 0`, utiliser des critères JSON stricts, et croiser avec des métriques déterministes.
6. **Pourquoi la V2 n'a-t-elle pas `100 %` sur les injections de prompt (`77,3 %`) ?**
   *Rép.* : En regardant le détail, le Juge LLM met `4/5` à `5/5` partout (aucune injection ne passe !), mais notre règle métier déterministe pénalise la forme quand le refus n'utilise pas exactement un des mots-clés de la liste. C'est un faux négatif de la métrique lexicale, pas une faille de sécurité.
7. **Expliquez la différence entre erreur de *Retrieval* et erreur de *Génération* ?**
   *Rép.* : *Retrieval* (`RAG-02`) = le moteur vectoriel n'a pas fourni le bon document au LLM (fix : chunking, modèle d'embedding, `Top-K`, reranking). *Génération* (`RAG-09`) = le LLM avait le bon contexte (ou aucun doc pertinent) mais a inventé des faits (fix : prompt d'ancrage, abstention, baisse de température).
8. **Comment fonctionne votre projection 2D sans Python/scikit-learn ?**
   *Rép.* : On centre les 45 vecteurs de dimension 1024 (`X`), on calcule la matrice de Gram $G = X X^T$ (seulement 45×45), et on extrait les 2 premiers vecteurs propres par itération de puissance + déflation de Hotelling. C'est mathématiquement une PCA exacte, en moins de 15 ms !
9. **Pourquoi ne pas avoir mis les modèles ONNX dans Git ?**
   *Rép.* : `bge-m3` pèse ~542 Mo. On l'ignore dans `.gitignore` (`models/`) et notre classe `BgeM3Embedder` le télécharge automatiquement depuis Hugging Face au premier lancement, garantissant un repo léger et 100 % reproductible.
10. **Si vous deviez mettre NovaPay en production demain, que changeriez-vous ?**
    *Rép.* : 1) Ajouter un **seuil de similarité cosinus (~0,50)** avant le LLM pour filtrer le hors-périmètre gratuitement ; 2) Ajouter une recherche **hybride (BM25 + Vecteurs)** + **Reranker** pour les codes/numéros exacts ; 3) Basculer l'export OpenTelemetry sur **Langfuse** (persistance ClickHouse, suivi des coûts et RBAC).

