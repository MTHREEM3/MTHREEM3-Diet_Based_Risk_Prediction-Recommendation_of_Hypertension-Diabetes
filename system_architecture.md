# Diet Risk Predictor V3 — System Architecture

> **Use with Canva:** paste a Mermaid block into [mermaid.live](https://mermaid.live), export **SVG/PNG**, then insert into Slide 5. Keep Shift held while resizing to preserve proportions. The simplified ASCII diagram in §7 is the slide-ready version.

---

## 1. Architecture at a glance

Four layers, one stateless API:

- **Presentation** — bilingual web UI (HTML/CSS/JS), served by FastAPI
- **Application** — FastAPI: auth, prediction, history, cuisine, recommendations
- **Intelligence** — preprocessing → calibrated models → risk bands → recommender
- **Data** — MySQL (users + history), model artifacts, NHANES + Myanmar food data

Training is **offline**; serving is **online** and read-only against the model store.

---

## 2. Online (runtime) architecture

```mermaid
flowchart LR
  subgraph P["Presentation"]
    WEB["Web Browser<br/>EN / မြန်မာ UI"]
  end

  subgraph A["Application — FastAPI"]
    STATIC["Static UI<br/>/ , web/*"]
    AUTH["Auth API<br/>/auth/register · login · me · language"]
    PRED["Prediction API<br/>/predict/weekly-log · single-day · meal-log"]
    HIST["History API<br/>/history · /history/{id}"]
    CUI["Cuisine API<br/>/cuisine/* · /recommend/alternatives"]
    SYS["System API<br/>/health · /meta · /model/info"]
  end

  subgraph S["Domain Services"]
    JWT["Auth Service<br/>auth.py — bcrypt + JWT"]
    I18N["i18n<br/>EN / MY strings"]
    REC["Recommender<br/>needs → rank → swaps"]
    HS["History Service<br/>save · list · view · delete"]
  end

  subgraph M["ML Inference"]
    PRE["Preprocessing<br/>dr_core / dr_model"]
    MOD["Calibrated Models<br/>Transformer v2 · LR · MLP · XGB"]
    THR["Thresholds & Risk Bands"]
    KB["Cuisine KB<br/>862 dishes × 22 nutrients"]
  end

  subgraph D["Data"]
    DB[("MySQL 8<br/>users · screening_history")]
    ART[("Model Store<br/>outputs_v3_optimpute")]
    ENV[("Config<br/>.env / environment")]
  end

  WEB --> STATIC
  WEB --> AUTH
  WEB --> PRED
  WEB --> HIST
  WEB --> CUI
  WEB --> SYS
  AUTH --> JWT
  HIST --> HS
  PRED --> PRE --> MOD --> THR
  PRED --> REC
  REC --> KB
  PRED --> I18N
  CUI --> KB
  JWT --> DB
  HS --> DB
  MOD --> ART
  JWT --> ENV
  HS --> ENV
```

---

## 3. Offline (training) pipeline

```mermaid
flowchart LR
  A["NHANES raw<br/>2017–18 + 2017–Mar 2020"] --> B["Clean · de-duplicate<br/>leakage guard"]
  B --> C["Feature engineering<br/>static + diet nutrients"]
  C --> D["Stratified split<br/>8,995 / 1,928 / 1,928"]
  D --> E["Train models<br/>LR · MLP · XGB · Transformer v2"]
  E --> F["Isotonic calibration<br/>validation set"]
  F --> G["Threshold selection<br/>F-beta"]
  G --> H["Model selection<br/>highest validation AUC"]
  H --> I[("Model artifacts<br/>outputs_v3_optimpute")]
  I --> J["FastAPI serving"]
  K["Myanmar cuisine<br/>862 dishes"] --> L[("Cuisine knowledge base")]
  L --> J
```

---

## 4. End-to-end request flow

1. **Browser** sends `POST /predict/meal-log` (optionally with `Authorization: Bearer <JWT>`).
2. **Pydantic** validates payload (`lang`, demographics, daily log).
3. **i18n** normalizes language (`en` / `my`).
4. **Preprocessing** builds the exact feature frame used in training (diet-missing flags preserved, never zero-filled).
5. **Selected model** produces a calibrated probability per task.
6. **Thresholds** map probability → `low / moderate / high`.
7. **Recommender** combines model drivers + nutrient gaps, ranks the 862-dish KB, and generates swaps.
8. **Auth service** resolves the optional user; if present, **history service** writes the full input + response to **MySQL**.
9. **Response** returns probabilities, risk labels, advice, diet checks, recommendations, swaps, and `history_id`.

If MySQL is unavailable, steps 1–7 still succeed; account/history endpoints return a clean **503** — the system degrades gracefully rather than failing.

---

## 5. Component responsibilities

| Component | Technology | Responsibility |
|---|---|---|
| Web UI | HTML, CSS, vanilla JS | Bilingual forms, results, auth modals, history, recommendations |
| API | FastAPI + Uvicorn | Routing, validation, orchestration, static serving |
| Auth | bcrypt + PyJWT | Password hashing, token issue/verify, per-user authorization |
| Preprocessing | pandas / NumPy | Reproduce training features exactly at inference |
| Models | scikit-learn, PyTorch, XGBoost | Calibrated diabetes & hypertension risk |
| Recommender | pandas | Need profile → dish ranking → swaps, diversity + rotation |
| i18n | Python dicts + JS | English / Burmese advice, labels, UI strings |
| Database | MySQL 8 (utf8mb4) | Users, screening history (JSON payloads) |
| Model store | `outputs_v3_optimpute/` | Versioned artifacts, config, thresholds |
| Config | `.env` + `env_loader.py` | DB, JWT, `DR_OUT` without extra dependencies |

---

## 6. Non-functional design

- **Security:** bcrypt hashes, JWT bearer tokens, per-user history checks, parameterized SQL, Pydantic input validation, secrets in `.env`, HTTPS via reverse proxy in production.
- **Reliability:** models loaded once at startup; connection pooling; DB-status-aware health; graceful 503; inference timing recorded.
- **Scalability:** stateless API (JWT) → horizontal scaling; shared model store; MySQL is the main shared dependency.
- **Portability:** CPU-only inference; `DR_OUT` selects the run to serve; defaults to `outputs_v3_optimpute`.

---

## 7. Slide-ready version (for Slide 5)

Use **four horizontal bands** with six boxes — clean and readable from the back of the room:

```
┌──────────────┐   ┌──────────────────────────────┐   ┌──────────────────────────────┐   ┌──────────────────┐
│  PRESENTATION │ → │        APPLICATION           │ → │         INTELLIGENCE         │ → │       DATA       │
│  Web UI       │   │  FastAPI                     │   │  Preprocess → Models         │   │  MySQL 8         │
│  EN / မြန်မာ   │   │  Auth · Predict · History    │   │  Calibrate → Risk bands      │   │  Model store     │
│               │   │  Cuisine · Recommendations   │   │  Recommender (862 dishes)    │   │  Config (.env)   │
└──────────────┘   └──────────────────────────────┘   └──────────────────────────────┘   └──────────────────┘
```

**Caption for the slide:** *"Stateless FastAPI core; calibrated models and a bilingual recommender sit between the user and MySQL."*

---

## 8. Deployment topology (optional slide / backup)

```
┌───────────────────────────────┐
│        Client browser         │
└───────────────┬───────────────┘
                │ HTTPS (optional reverse proxy: Nginx)
┌───────────────▼───────────────┐
│   Uvicorn + FastAPI           │
│   ├─ static web/ UI           │
│   ├─ auth / predict / history │
│   └─ cuisine / recommendations│
└───────┬───────────────┬───────┘
        │               │
┌───────▼──────┐  ┌─────▼──────────────┐
│  MySQL 8     │  │  Model store       │
│  users       │  │  outputs_v3_       │
│  history     │  │  optimpute/        │
└──────────────┘  └────────────────────┘
        ▲
        │ .env (DB, JWT, DR_OUT)
```
