<div align="center">

# 🜂 NetraAI
### *Agentic Real-Time Vision Intelligence Platform*

**नेत्र** *(Sanskrit: eye)* + **AI** — *the seeing, reasoning, and judging mind for every camera on Earth.*

[![Status](https://img.shields.io/badge/status-production--ready-success)]()
[![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)]()
[![FastAPI](https://img.shields.io/badge/FastAPI-async-009688?logo=fastapi&logoColor=white)]()
[![React](https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=black)]()
[![Vite](https://img.shields.io/badge/Vite-6.4-646CFF?logo=vite&logoColor=white)]()
[![Ollama](https://img.shields.io/badge/Ollama-local%20LLM-000000)]()
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF)]()
[![Postgres](https://img.shields.io/badge/Postgres-Alembic-336791?logo=postgresql&logoColor=white)]()
[![Databricks](https://img.shields.io/badge/Databricks-Lakehouse-FF3621?logo=databricks&logoColor=white)]()
[![Docker](https://img.shields.io/badge/Docker-compose-2496ED?logo=docker&logoColor=white)]()
[![License](https://img.shields.io/badge/license-Proprietary-lightgrey)]()

> *Not another detector. A **customizable agentic nervous system** for live video — combining cutting-edge ML, multi-agent reasoning, and enterprise-grade engineering to deliver **real-time situational intelligence with measurable risk and impact** across any domain a camera can see.*

[**▶ Demo**](#-quickstart) · [**🧠 Architecture**](#-architecture) · [**🧩 Pipeline**](#-the-s0--s5-agentic-pipeline) · [**🛠 Stack**](#-technology-stack) · [**🚀 Roadmap**](#-roadmap--sensor-expansion)

</div>

---

## 🎯 The Problem

Traditional video analytics platforms stop at **detection** — *"a person was seen", "fire detected"*. They flood operators with raw alerts, lack situational reasoning, and cannot adapt to new domains without re-engineering.

A single mid-sized city has **10,000+ cameras** producing **millions of motion alerts per day**, of which **<0.1% are actionable**. Genuine high-impact events get buried. Operators burn out. Money burns with them.

## 💡 The NetraAI Approach

A **graph-based agentic pipeline** where specialist AI components collaborate like a human operations team — they **see, understand, judge, and act** in real time.

| | **Traditional VMS** | **NetraAI** |
|---|---|---|
| Output | Bounding boxes & motion alerts | **Risk-scored, narrated intelligence events** |
| Reasoning | Rule-based | **Multi-agent LLM adjudication** (Manager + Adjudicator + Knowledge) |
| Customization | SDK re-engineering | **YAML + 38-block visual workflow designer** |
| False positives | Operator filters | **LLM-suppressed with explanation** |
| Edge intelligence | Cloud-dependent | **Local Ollama LLMs — sovereign, offline-capable** |
| MLOps | Manual model swaps | **Databricks + MLflow + Delta Lake + Vector Search** |
| Audit | Video archive only | **Tamper-evident `agent_audit` schema** |
| Domain coverage | One vertical | **Truly multipurpose** — fire, ANPR, PPE, perimeter, retail, defense |
| Deployment | Heavy appliance | **`docker-compose up`** |

---

## ✨ What Makes NetraAI High-Caliber

🧠 **Agentic, not algorithmic** — LLM agents adjudicate detector output, suppress false positives, and produce human-readable risk narratives.

🧩 **One platform, infinite verticals** — a single core pipeline reconfigures via YAML and **38 universal blocks** for public safety, fire/hazard, ANPR, industrial compliance, perimeter security, retail, or defense.

🛡 **Edge-sovereign AI** — **local Ollama** inference (Gemma-class, ~6 GB) means *no data leaves the premise*, no cloud-LLM bills, low latency.

⚖ **Risk & impact-first** — every event carries severity, confidence, recommended action, and a full audit lineage in dedicated `agent_audit` and `agent_knowledge` schemas.

🏭 **Production engineering from day one** — Dockerized, Alembic-migrated Postgres, Prometheus + Grafana, integration + smoke + WebSocket test suites, MLflow-tracked models.

🔬 **Cutting-edge stack** — YOLOv8 + custom fire/smoke, local multimodal LLMs, FAISS vector search, SSE/WebSocket streaming, FastAPI async core, React + Tailwind frontend, Databricks Lakehouse.

---

## 🧬 The S0 → S5 Agentic Pipeline

```
┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐
│   S0     │──▶│   S1     │──▶│   S2     │──▶│   S3     │──▶│   S4     │──▶│   S5     │
│Ingestion │   │Preprocess│   │  Scene   │   │ Anomaly  │   │ Agentic  │   │ Dispatch │
│          │   │          │   │ Analysis │   │Detection │   │Reasoning │   │          │
└──────────┘   └──────────┘   └──────────┘   └──────────┘   └──────────┘   └──────────┘
   RTSP/         Sample +       YOLOv8 +      Statistical     Manager +      WebSocket/
   File/         pHash dedup    Fire/Smoke    + ML hybrid     Adjudicator    SSE +
   Webcam/       + motion       + Vision      gating          + Knowledge    Audit log
   Drone         gating         OCR                           (RAG)
```

| Stage | Capability | Tech |
|---|---|---|
| **S0 — Ingestion** | Multi-source live feeds | OpenCV, async stream workers |
| **S1 — Preprocess** | Sampling, perceptual-hash dedup, motion gate | OpenCV, custom pHash |
| **S2 — Scene Analysis** | Object, person, fire/smoke, weapon, PPE, vehicle, plate/text | YOLOv8 + `fire_smoke.pt` + Ollama Vision OCR |
| **S3 — Anomaly Detection** | Behavioral & scene-level deviation gating | Statistical + ML hybrid, cross-camera correlation |
| **S4 — Agentic Reasoning** | Multi-LLM adjudication, risk scoring, intent inference, RAG | Local LLMs (Ollama) + FAISS + 39 agent tools |
| **S5 — Dispatch** | Risk-scored events, alerts, audit | FastAPI + WebSocket/SSE + Postgres |

Live frame thumbnails for every stage stream over `ws://…/ws/pipeline` to the operator UI.

---

## 🏗 Architecture

### High-Level System

```mermaid
flowchart TB
    subgraph EDGE["🟢 Edge / On-Premise"]
        CAMS[Cameras<br/>RTSP • IP • Drone • Webcam]
        ING[Ingestion Workers<br/>OpenCV async]
        PRE[Preprocessor<br/>Sample • pHash • Motion]
        DET[Detection Suite<br/>YOLOv8 • Fire/Smoke • OCR]
        ANO[Anomaly Engine<br/>Stat + ML]
        OLLAMA[(Ollama Runtime<br/>Gemma Vision + Adjudicator)]
        AGT[Agent Layer<br/>Manager • Adjudicator • Knowledge]
    end

    subgraph CORE["⚙ Application Core — FastAPI"]
        API[FastAPI Async API :8000]
        WS[WebSocket / SSE Server]
        COMP[Pipeline Composer<br/>38-Block Registry]
    end

    subgraph DATA["💾 Data & State"]
        PG[("PostgreSQL<br/>events • cameras<br/>agent_audit • agent_knowledge")]
        FAISS[(FAISS Vector Index<br/>historical incidents)]
        FS[Object Storage<br/>frames • clips]
    end

    subgraph UI["🖥 Operator Layer — React + Vite"]
        REACT[Operator Dashboard]
        DESIGNER[Workflow Designer]
        CHAT[Agent Chat]
    end

    subgraph CLOUD["☁ Databricks Lakehouse"]
        DELTA[Delta Lake]
        MLF[MLflow Registry]
        SPARK[Spark Analytics]
        VS[Vector Search]
    end

    subgraph OBS["📊 Observability"]
        PROM[Prometheus]
        GRAF[Grafana]
    end

    CAMS --> ING --> PRE --> DET --> ANO --> AGT
    AGT <--> OLLAMA
    AGT <--> FAISS
    AGT --> API
    DET --> API
    API --> WS --> REACT
    API <--> PG
    API <--> FS
    REACT --> DESIGNER
    REACT --> CHAT
    PG --> DELTA --> SPARK --> MLF
    DELTA --> VS
    MLF -. "new model" .-> DET
    API --> PROM --> GRAF
```

### Agentic Reasoning (S4 Detail)

```mermaid
flowchart LR
    IN[S3 output<br/>detections + anomaly flags] --> MGR[Manager Agent<br/>intent routing • tool selection]
    MGR -->|39 tools| TOOL1[Anomaly • Cross-Cam<br/>Diagnostics • Analytics]
    MGR --> RAG[(Knowledge RAG<br/>FAISS / Vector Search)]
    MGR --> ADJ[Adjudicator LLM<br/>second-opinion CoT]
    ADJ --> RISK[Risk & Impact Scorer<br/>severity • confidence • action]
    RISK --> AUDIT[(agent_audit<br/>tamper-evident)]
    RISK --> OUT[S5 Dispatch]
```

### Repository Anatomy

```
NetraAI/
├── src/uni_vision/
│   ├── agent/              ← Manager + Adjudicator + tools (39) + knowledge RAG
│   ├── api/                ← FastAPI routes: pipeline, cameras, chat, risk
│   ├── manager/            ← pipeline_composer, workflow_designer (38 blocks)
│   ├── detection/          ← YOLOv8, fire/smoke, weapon, PPE wrappers
│   ├── ocr/                ← Vision-LLM OCR via Ollama
│   ├── ingestion/          ← async RTSP / file / webcam workers
│   ├── preprocessing/      ← sampling, pHash dedup, motion gating
│   ├── postprocessing/     ← risk scoring, dispatch
│   ├── orchestrator/       ← stage graph executor
│   ├── databricks/         ← Lakehouse / MLflow / Vector Search clients
│   ├── monitoring/         ← Prometheus metrics, audit
│   ├── storage/            ← Postgres ORM + repositories
│   ├── visualizer/         ← annotation overlays
│   └── contracts/, common/, components/
├── univision/              ← React 18 + Vite 6.4 + TypeScript + Tailwind frontend
├── alembic/versions/       ← 4 migrations: schema, perf indexes, agent_knowledge, agent_audit
├── config/                 ← cameras.yaml, models.yaml, default.yaml, prometheus, grafana
├── databricks_notebooks/   ← 6 notebooks: setup, Delta, MLflow, Spark, Vector Search, full pipeline
├── tests/                  ← unit + integration + smoke + WebSocket suites
├── scripts/                ← model download, training (fire_smoke), Databricks deploy
├── docker-compose.yml      ← one-command bring-up
├── Dockerfile              ← backend image
├── pyproject.toml          ← Python 3.12, uv-managed
└── README.md
```

---

## 🧩 Features

### 📡 Ingestion & Streaming
- Multi-source live feeds: **RTSP, IP camera, USB webcam, drone (MAVLink-ready), file, HLS**
- Async stream workers (OpenCV)
- Per-camera YAML config (`config/cameras.yaml`)
- Auto-reconnection, backpressure, frame-rate adaptation
- WebSocket `/ws/pipeline` and SSE channels for live operator UI

### 🎯 Detection Suite
- **YOLOv8** general object detection (`yolov8n.pt`)
- **Custom fire/smoke detector** (`fire_smoke.pt`) — domain-trained
- **PPE, weapon, vehicle, person, license-plate** detection blocks
- **Vision-LLM OCR** for plates, signage, in-scene text via Ollama
- Pluggable model registry (`config/models.yaml`)

### 🚨 Anomaly Detection
- Statistical baselines (motion, density, dwell-time)
- ML-based behavioral anomaly gating
- Cross-camera correlation
- **Perceptual-hash deduplication** to kill duplicate alerts

### 🤖 Agentic Reasoning Layer
- **Manager Agent** — orchestrates pipeline, routes intent, selects tools
- **Adjudicator LLM** — second-opinion CoT to suppress false positives
- **Knowledge Agent** — RAG over historical incidents (FAISS / Databricks Vector Search)
- **39 agent tools** — anomaly detection, cross-camera lookup, diagnostics, analytics, feedback recording
- **Chain-of-Thought risk & impact scoring**
- Human-readable narratives — *"Smoke + no human + after-hours → likely electrical fault, dispatch maintenance"*
- Full audit log in `agent_audit` schema (tamper-evident)

### 🎨 Workflow Designer (No-Code)
- **38 universal blocks** across 9 categories: Ingestion, Detection, OCR, Analysis, Anomaly, Tracking, Post-Processing, Dispatch, Utility
- Drag-and-drop pipeline composition in the React UI
- Built-in templates: General Surveillance Starter, ANPR (Legacy)
- Hot-reload — change YAML or graph, no restart

### 🖥 Operator Dashboard (React + Vite + Tailwind)
- Live multi-camera grid with overlayed detections
- Per-stage pipeline thumbnails (S0–S5) via WebSocket
- Risk-prioritized event timeline
- **Agent chat** — *"any anomalies near gate 3 today?"*
- Camera diagnostics, health, FPS, latency
- Zustand state (`pipelineMonitorStore`)

### 💾 Storage, Audit & Compliance
- **PostgreSQL** with **Alembic** migrations
- Tables: `detection_events`, `camera_sources`, `ocr_audit_log`, `agent_audit`, `agent_knowledge`
- Tamper-evident audit chain
- Retention policies, GDPR / DPDP-aware fields

### 📊 Observability & Ops
- **Prometheus** metrics (`DETECTIONS_TOTAL`, latency, FPS, agent calls)
- Alert rules (`config/prometheus_alerts.yml`)
- **Grafana** provisioned dashboards
- Structured JSON logs
- Test suites: unit, integration, smoke, WebSocket

### 🧪 MLOps & Scale (Databricks)
- **Delta Lake** event lake for retraining
- **MLflow** experiment tracking + model registry
- **Spark** distributed analytics
- **Databricks Vector Search** for incident similarity
- 6 ready-to-run notebooks in `databricks_notebooks/`
- Automated retraining (`scripts/train_fire_smoke.py`)

---

## 🛠 Technology Stack

<table>
<tr><td>

**🤖 AI / ML**
- YOLOv8 (Ultralytics)
- Custom `fire_smoke.pt`
- **Ollama** v0.17.7 (local LLM runtime)
- Gemma-class vision + reasoning models
- FAISS vector search
- pHash deduplication

</td><td>

**⚙ Backend**
- Python 3.12
- FastAPI (async)
- Uvicorn ASGI
- OpenCV
- SQLAlchemy + Alembic
- PostgreSQL
- WebSocket / SSE

</td></tr>
<tr><td>

**🎨 Frontend**
- React 18 + TypeScript
- Vite 6.4.1
- Tailwind CSS
- Zustand
- React Flow (workflow designer, 38 blocks)

</td><td>

**☁ MLOps & Data**
- Databricks Lakehouse
- Delta Lake
- MLflow
- Apache Spark
- Databricks Vector Search

</td></tr>
<tr><td>

**🔧 DevOps & Observability**
- Docker + Docker Compose
- Prometheus + Grafana
- Pytest (unit/integration/smoke/WS)
- GitHub Actions–ready
- Makefile automation

</td><td>

**📡 Standards & Protocols**
- RTSP / ONVIF
- MAVLink-ready
- OpenAPI / Swagger
- JWT (extensible to OIDC / SSO)
- GDPR / DPDP-aware

</td></tr>
</table>

---

## 🚀 Quickstart

### Prerequisites
- Docker & Docker Compose
- (Optional) NVIDIA GPU + drivers for accelerated YOLO/Ollama
- Python 3.12 + Node 20 *(only if running outside Docker)*

### One-command bring-up
```bash
git clone https://github.com/shubro18202758/NetraAI.git
cd NetraAI
cp .env.example .env          # set DB / Ollama / camera defaults
docker-compose up -d
```

### Service map
| Service | URL |
|---|---|
| Backend API + Swagger | http://localhost:8000/docs |
| Operator Dashboard | http://localhost:5176 |
| Ollama runtime | http://localhost:11434 |
| Postgres | localhost:5432 |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 |

### Local-dev (no Docker)
```bash
# Backend
uv sync
alembic upgrade head
python -m uni_vision.api          # → :8000

# Frontend
cd univision
npm install
npm run dev                       # → :5176
```

### Add a camera
```yaml
# config/cameras.yaml
- id: cam-07
  name: Warehouse-B North
  source: rtsp://user:pass@10.0.0.7:554/stream1
  pipeline: general_surveillance_starter
  enabled: true
```
Hot-reloads. No restart.

---

## 🧠 Agent Tooling (39 tools)

The Manager Agent calls tools exposed in `src/uni_vision/agent/graph_tools.py` — including:

- **Detection analytics:** `get_frequent_detections`, `get_cross_camera_detections`, `analyze_detection_patterns`
- **Anomaly:** `detect_detection_anomalies`, `record_detection_feedback`
- **Diagnostics:** `diagnose_camera`, `run_analytics_query`
- **Pipeline control:** start / stop / inspect / reconfigure pipelines
- **Knowledge RAG:** semantic recall over `agent_knowledge` and FAISS index

All tool invocations are logged in `agent_audit` for full reproducibility.

---

## 🧪 Testing & Quality

```bash
pytest tests/unit              # fast, isolated
pytest tests/integration       # API lifecycle, dispatcher, WS, pipeline smoke
pytest -k websocket            # WS broadcast + reconnect
ruff check . && ruff format .  # CI-green linter & formatter
```

CI: ruff lint + format + full pytest suite, all green on `main`.

---

## 📁 Configuration

| File | Purpose |
|---|---|
| `config/default.yaml` | Runtime defaults — Ollama model, DB, scene defaults |
| `config/cameras.yaml` | Camera fleet (id, source, pipeline, geo) |
| `config/models.yaml` | Detector model registry |
| `config/prometheus.yml` | Metrics scrape config |
| `config/prometheus_alerts.yml` | Alert rules |
| `config/grafana/` | Provisioned dashboards |
| `alembic/versions/` | DB migrations (4) |

---

## 🛣 Roadmap — Sensor Expansion

NetraAI is **camera-and-sensor-agnostic by design**. Live-feed substrate evolves from "any camera" → "any perception source":

| Phase | Capability |
|---|---|
| **✅ Now** | RTSP / ONVIF, USB / webcam, recorded files, HLS |
| **🟡 0–3 mo** | PTZ control (agent-driven slew/zoom/track), body-cams over LTE/WebRTC, dash-cams, dual-stream optimization |
| **🟠 3–6 mo** | Drone (MAVLink + RTSP, geo-tagged frames), thermal/IR (FLIR), 360° fisheye, edge-AI cameras (Axis ARTPEC) |
| **🔵 6–12 mo** | **Multimodal sensor fusion** — LiDAR, mmWave radar, acoustic (gunshot/glass-break), environmental IoT/MQTT (smoke, gas, temp), satellite imagery, wearable biometrics |
| **🟣 12 mo+** | **Autonomous Perception Mesh** — federated edge mesh, peer-to-peer agent gossip, 5G/private-LTE deployable units, satellite uplink fallback, third-party "Perception Block" SDK |

### Platform Roadmap (Beyond Sensors)
- Federated learning across sites (no raw video shared)
- On-device model distillation for ultra-low-power cameras
- Multilingual agent narratives (22 Indian languages + global)
- Voice-driven operator control
- Auto-generated compliance reports (DPDP, GDPR, SOC2, IMO)
- Marketplace for community-built blocks & detectors
- Digital-twin overlay on site BIM / 3-D models

---

## 🌍 Strategic Impact

| Sector | Outcome |
|---|---|
| 🏙 **Smart cities & public safety** | Turn 10,000s of passive cameras into a prioritized response network |
| 🏭 **Industry & critical infra** | Early fire / PPE / hazard detection with reasoned escalation |
| 🛡 **Defense & border ops** | Drones + perimeter feeds become continuously adjudicated intel streams |
| 🚒 **Disaster response** | Rapid-deploy drone + thermal mesh with on-site agent reasoning |
| 🐅 **Wildlife & conservation** | Anti-poaching, species tracking with edge-only sovereignty |
| 🏥 **Healthcare & elder-care** | Fall detection, wandering, with privacy-preserving local LLMs |

### UN SDG Alignment
**SDG 3** Health · **SDG 9** Industry & Infrastructure · **SDG 11** Sustainable Cities · **SDG 13** Climate Action · **SDG 15** Life on Land · **SDG 16** Peace, Justice & Strong Institutions

---

## 💰 Cost Posture (Minimal)

| Item | Indicative |
|---|---|
| Edge inference box (8–16 cams, RTX 4060/4070, 32 GB RAM) | ~$1,500 one-time |
| Cameras (reuse existing CCTV) | $0 |
| Software stack (FastAPI, Postgres, Ollama, YOLOv8, React — all OSS) | $0 |
| Local LLM (Gemma-class via Ollama) | $0 |
| Optional Databricks (fleet MLOps, pilot tier) | ~$200/mo |
| Deployment (≈1 engineer-week) | ~$1,500 |
| **Per-site total** | **≈ $3,000 one-time + $30–250/mo** |

Legacy enterprise VMS + analytics: **$50k–$250k per site** with vendor lock-in. NetraAI delivers superior agentic intelligence at **~5–10% of that cost**.

---

## 📚 Documentation Index

| Document | Scope |
|---|---|
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | Detailed component architecture |
| [`TECHNICAL_DOCUMENTATION.md`](TECHNICAL_DOCUMENTATION.md) | Module-by-module reference |
| [`SYSTEM_WALKTHROUGH.md`](SYSTEM_WALKTHROUGH.md) | End-to-end runtime walkthrough |
| [`DEPLOYMENT.md`](DEPLOYMENT.md) | Production deployment guide |
| [`PRESENTATION_KNOWLEDGE_BASE.md`](PRESENTATION_KNOWLEDGE_BASE.md) | Demo & pitch knowledge base |
| [`spec.md`](spec.md) / [`prd.md`](prd.md) | Specification & product requirements |
| [`databricks_notebooks/`](databricks_notebooks/) | Lakehouse / MLflow / Vector Search notebooks |

---

<div align="center">

## 🜂 The Bottom Line

**NetraAI is a customizable agentic nervous system for live video.**

Cutting-edge ML × multi-agent reasoning × enterprise engineering → **real-time situational intelligence with measurable risk and impact across any domain a camera can see.**

*Built to scale to a billion cameras. Built to make every one of them think.*

---

**नेत्र • AI**
*See. Understand. Judge. Act.*

</div>
