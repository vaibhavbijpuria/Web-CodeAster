# Web Code_Aster

A full-stack web-based **finite element analysis (FEA)** platform built on top of [Code_Aster](https://www.code-aster.org), the open-source structural and thermomechanical solver developed by EDF. The application provides a browser-based CAE workbench with a 3D viewport, `.comm` command editor, real-time solver execution, and GPU-accelerated computation.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     FRONTEND  (Next.js 14)                      │
│  3D Viewport (Three.js/R3F) │ .comm Editor (Monaco) │ MUI 5 UI │
└───────────────────────────┬─────────────────────────────────────┘
                            │  REST / WebSocket
┌───────────────────────────▼─────────────────────────────────────┐
│                     BACKEND  (FastAPI)                           │
│  Project CRUD │ Mesh I/O │ Analysis config │ Job orchestration   │
│                                                                 │
│  ┌──────────────┐  ┌──────────────────┐  ┌───────────────────┐  │
│  │ comm_generator│  │ process_manager  │  │ gpu_solver.py     │  │
│  │ builds .comm  │  │ runs as_run      │  │ CUDA sparse solve │  │
│  └──────┬───────┘  └────────┬─────────┘  └────────┬──────────┘  │
│         │                   │                      │             │
│  ┌──────▼───────────────────▼──────────────────────▼──────────┐  │
│  │               Celery + Redis (job queue)                   │  │
│  └────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
         │                        │
┌────────▼────────┐    ┌──────────▼──────────┐
│  Code_Aster     │    │  GPU Engine (CUDA)  │
│  /opt/aster     │    │  cuSPARSE/cuBLAS    │
│  as_run binary  │    │  webaster_gpu       │
└─────────────────┘    └─────────────────────┘
```

## Tech Stack

| Layer | Technologies |
|-------|-------------|
| **Frontend** | Next.js 14 (App Router), React 18, TypeScript, Material UI 5, React Three Fiber, Three.js, Monaco Editor, Zustand, Chart.js, NextAuth.js |
| **Backend** | Python 3.11+, FastAPI, SQLAlchemy 2, Pydantic v2, Celery, Redis, NumPy, SciPy, h5py, meshio |
| **GPU Engine** | C++17, CUDA 12+, cuSPARSE, cuBLAS, cuSOLVER, pybind11, CMake |
| **Database** | PostgreSQL 16 (production) / SQLite (local dev) |
| **Infrastructure** | Docker Compose, Kubernetes (manifests in `k8s/`), Nginx, GitHub Actions CI/CD |
| **Auth** | Azure AD SSO via NextAuth.js (with dev credentials fallback) |

## Project Structure

```
Web_CodeAster/
├── frontend/                  # Next.js 14 application
│   └── src/
│       ├── app/               # App Router pages
│       │   └── (dashboard)/   # Protected pages
│       │       ├── workbench/ # Main CAE workspace + 3D viewport
│       │       ├── projects/  # Project management
│       │       ├── mesh/      # Mesh import / preview
│       │       ├── materials/ # Material library & editor
│       │       ├── analysis/  # Analysis configuration & .comm editor
│       │       ├── results/   # Post-processing & charts
│       │       ├── jobs/      # Job queue dashboard
│       │       └── settings/  # User preferences
│       ├── components/
│       │   ├── viewport/      # 3D viewport (R3F), contour rendering
│       │   ├── editor/        # Monaco .comm editor, syntax validator
│       │   ├── forms/         # Material, BC, Load, Contact editors
│       │   ├── panels/        # Properties, Console, Model Tree
│       │   ├── dialogs/       # Export, Import dialogs
│       │   └── results/       # Charts, contour legends
│       ├── stores/            # Zustand state (project, mesh, analysis, results)
│       ├── services/          # API client with snake↔camel conversion
│       └── types/             # TypeScript type definitions
│
├── backend/                   # FastAPI application
│   ├── api/                   # REST endpoints
│   │   ├── projects.py        # Project CRUD
│   │   ├── meshes.py          # Mesh upload / parse (MED, UNV, GMSH, STL)
│   │   ├── materials.py       # Material CRUD + catalog
│   │   ├── analysis.py        # Analysis config endpoints
│   │   ├── jobs.py            # Job submission / status / cancel
│   │   ├── results.py         # Result field retrieval
│   │   ├── demo.py            # Analytical FEA demo solver (5 analysis types)
│   │   ├── catalog.py         # Code_Aster command catalog API
│   │   └── websocket.py       # Real-time solver progress via WS
│   ├── aster/                 # Code_Aster integration layer
│   │   ├── process_manager.py # Subprocess runner for as_run
│   │   ├── comm_generator.py  # .comm file builder (DEBUT→FIN)
│   │   ├── analysis_types.py  # Solver type → Code_Aster command mapping
│   │   ├── template_library.py# Pre-built .comm templates
│   │   ├── med_reader.py      # MED/HDF5 result parser
│   │   ├── result_extractor.py# Field extraction (DEPL, SIGM, etc.)
│   │   ├── catalog_parser.py  # Command catalog parser
│   │   └── contact_manager.py # DEFI_CONTACT generation
│   ├── services/              # Business logic (job, analysis, export, report)
│   ├── models/                # SQLAlchemy ORM + Pydantic schemas
│   ├── config/                # Settings, logging, Celery app
│   ├── gpu/                   # GPU solver Python bindings
│   └── tests/                 # pytest test suite
│
├── gpu_engine/                # C++/CUDA FEA solver
│   ├── include/               # Headers (webaster_gpu.h)
│   ├── src/                   # CUDA kernels, assembly, solvers
│   ├── tests/                 # GoogleTest unit tests
│   └── CMakeLists.txt
│
├── Code_Aster/                # Vendored upstream Code_Aster source + tests
│   └── astest/                # ~4200 official .comm test files
│
├── docker/                    # Dockerfiles + nginx.conf
├── k8s/                       # Kubernetes deployment manifests
├── .github/                   # CI/CD workflows
├── docker-compose.yml         # Full-stack local deployment
├── docker-compose.gpu.yml     # GPU override
└── .env.example               # Environment variable template
```

## Supported Analysis Types

| Analysis | Code_Aster Command | Solver | Result Fields |
|----------|-------------------|--------|---------------|
| **Linear Static** | `MECA_STATIQUE` | MUMPS (direct) | Displacement, Bending stress σ_xx, Von Mises σ_vm |
| **Thermal** | `THER_LINEAIRE` | MUMPS | Temperature, Heat flux q_x, Gradient ∇T, Thermal stress |
| **Modal** | `MODE_MECA` / `CALC_MODES` | Sorensen/Lanczos | Eigenfrequencies, Mass-normalized mode shapes |
| **Nonlinear Static** | `STAT_NON_LINE` | Newton-Raphson | Displacement, σ_vm, Plastic strain ε_p, Plastic zone |
| **Dynamic Transient** | `DYNA_VIBRA` | Newmark-β (implicit) | Timestep displacements, Velocity, Max envelope |

## Getting Started

### Prerequisites

- **Python 3.11+** with `pip`
- **Node.js 18+** with `npm`
- (Optional) **Docker & Docker Compose** for containerized deployment
- (Optional) **Code_Aster** installed at `ASTER_ROOT` for production solver
- (Optional) **NVIDIA GPU + CUDA 12+** for GPU-accelerated solving

### Local Development (no Docker, no Code_Aster needed)

The application runs locally using SQLite and an analytical demo solver.

**1. Clone and set up the backend:**

```bash
cd backend
pip install -r requirements.txt
```

Verify `backend/.env` exists with local dev config (created automatically, or copy from below):

```env
DATABASE_URL=sqlite+aiosqlite:///./data/codeaster.db
DATABASE_CREATE_TABLES_ON_STARTUP=true
DEBUG=true
SECRET_KEY=local-dev-secret-key-change-in-prod
CORS_ORIGINS=["http://localhost:3000","http://127.0.0.1:3000"]
REDIS_URL=redis://localhost:6379/0
UPLOAD_DIR=./data/uploads
PROJECT_DIR=./data/projects
```

**2. Start the backend:**

```bash
cd backend
python -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

The API is available at `http://localhost:8000` with interactive docs at `http://localhost:8000/docs`.

**3. Set up and start the frontend:**

```bash
cd frontend
npm install
```

Create `frontend/.env.local`:

```env
NEXT_PUBLIC_API_URL=http://localhost:8000
NEXTAUTH_URL=http://localhost:3000
NEXTAUTH_SECRET=local-dev-secret-for-nextauth
```

```bash
npm run dev
```

Open `http://localhost:3000` in your browser.

**4. Run an analysis:**

1. Navigate to **Workbench**
2. Click **Load Demo Beam** (generates a 99-node TET4 cantilever mesh)
3. Select an analysis type from the **Properties** panel dropdown
4. Click **Run Analysis** (top toolbar play button)
5. Switch to the **Results** tab to view and toggle between result fields
6. The 3D viewport renders contour plots in real time

### Docker Deployment (production-like)

```bash
cp .env.example .env
# Edit .env with your secrets, Azure AD credentials, etc.

docker compose up -d --build
```

Services:
- **http://localhost** — Nginx reverse proxy → frontend + API
- **http://localhost:8000** — Backend API (direct)
- **http://localhost:3000** — Frontend (direct)

For GPU support:

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
```

### Kubernetes Deployment

```bash
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/
```

Manifests include: backend, frontend, Celery worker, PostgreSQL, Redis, Ingress, HPA, ConfigMap, and Secrets.

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Health check |
| `GET/POST` | `/api/projects/` | List / create projects |
| `GET/POST` | `/api/meshes/` | List / upload meshes (MED, UNV, GMSH, STL) |
| `GET/POST` | `/api/materials/` | Material CRUD + catalog |
| `GET/POST` | `/api/analyses/` | Analysis configuration |
| `POST` | `/api/jobs/` | Submit analysis job |
| `GET` | `/api/jobs/{id}` | Job status + progress |
| `GET` | `/api/results/{id}` | Retrieve result fields |
| `GET` | `/api/catalog/` | Code_Aster command catalog |
| `GET` | `/api/demo/mesh` | Demo beam mesh (TET4) |
| `POST` | `/api/demo/run` | Run analytical demo solver |
| `GET` | `/api/gpu/status` | GPU device info |
| `WS` | `/ws/jobs/{id}` | Real-time solver progress |

Full OpenAPI docs: `http://localhost:8000/docs`

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `DATABASE_URL` | `sqlite+aiosqlite:///./data/codeaster.db` | Database connection string |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis for Celery broker + cache |
| `ASTER_ROOT` | `/opt/codeaster` | Code_Aster installation path |
| `ASTER_VERSION` | `17.1` | Code_Aster version |
| `CODE_ASTER_BIN` | `as_run` | Code_Aster executable |
| `NEXT_PUBLIC_API_URL` | `http://localhost:8000` | Backend URL for frontend |
| `NEXTAUTH_SECRET` | — | NextAuth.js session secret |
| `AZURE_AD_TENANT_ID` | — | Azure AD tenant for SSO |
| `AZURE_AD_CLIENT_ID` | — | Azure AD client ID |
| `GPU_DEVICE_ID` | `0` | CUDA device index |
| `GPU_MEMORY_POOL_SIZE` | `2048` | GPU memory pool (MB) |
| `CELERY_BROKER_URL` | `redis://localhost:6379/1` | Celery message broker |
| `SECRET_KEY` | — | API signing key |

## How It Works

### Solver Pipeline (Production)

```
User configures analysis in UI
        │
        ▼
Backend generates .comm file (comm_generator.py)
        │
        ▼
Job submitted to Celery queue
        │
        ├──► Code_Aster path: as_run executes .comm → writes result.med
        │
        └──► GPU path: webaster_gpu CUDA solver → writes results to DB
        │
        ▼
med_reader.py / result_extractor.py parses output
        │
        ▼
Results streamed to frontend via WebSocket
        │
        ▼
3D viewport renders contour plots (React Three Fiber)
```

### Demo Solver (Local Development)

When Code_Aster is not installed, `POST /api/demo/run` provides physics-based analytical solutions:

- **Linear Static** — Euler-Bernoulli cantilever beam theory (Ku = F)
- **Thermal** — 1D Fourier steady-state with volumetric source (-k∇²T = q)
- **Modal** — Beam eigenfrequency extraction (β_nL coefficients)
- **Nonlinear** — Incremental plasticity with radial return (bilinear hardening)
- **Dynamic** — Newmark-β time integration with modal superposition

## Testing

**Backend:**

```bash
cd backend
python -m pytest tests/ -v
```

**Frontend:**

```bash
cd frontend
npm test
```

**GPU Engine:**

```bash
cd gpu_engine/build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build .
ctest --output-on-failure
```

## License

This project wraps [Code_Aster](https://www.code-aster.org), which is distributed under the **GNU General Public License (GPL)**. The vendored upstream source is located in `Code_Aster/`. The web application layers (frontend, backend API, GPU engine) are subject to the same license terms when linked with Code_Aster.
