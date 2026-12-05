# Signary

Static fingerspelling recognition, with honest confidence.

Signary reads ASL fingerspelling handshapes from a camera or an uploaded image and
turns them into editable text. It tells you when it is unsure, and it refuses to
guess rather than naming a letter at random.

> **Status: pre-release. The shipped model performs at chance (3.85% top-1).**
> The software is complete and tested; the model is not usable. Read
> [`docs/AI_MODEL_CARD.md`](docs/AI_MODEL_CARD.md) §3 before evaluating this project.
> The remediation path is in [`docs/IMPLEMENTATION_ROADMAP.md`](docs/IMPLEMENTATION_ROADMAP.md).

---

## What it is

- A **closed, documented vocabulary**: 26 letters plus space, delete and rest,
  each with its expected handshape and known limitations.
- **One pipeline** for camera frames and uploads: MediaPipe detection → landmark
  crop → CNN → rejection policy.
- **Five distinguishable states**: `no_hand`, `rest`, `unknown`, `uncertain`,
  `recognized`. Only `recognized` inserts text.
- **Local-first**: no account, no cloud inference, no paid AI API, no stored images.

## What it is not

Not a sign-language translator. No grammar, syntax, motion, or non-manual markers.
Not an assistive or medical device. Not certified for emergency communication.
J and Z involve motion in canonical ASL and are recognised only as static
approximations — both are flagged low-reliability in the vocabulary.

## Quick start

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt

cd frontend
npm install
npm run build
cd ..

cd backend
..\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
```

Open <http://localhost:8000> for the landing page, `/app` for the recogniser,
`/api/docs` for the API.

Full instructions: [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md).

## Tests

```powershell
cd backend
..\.venv\Scripts\python.exe -m pytest -q        # 67 passed

cd ..\frontend
npx tsc --noEmit -p tsconfig.app.json           # clean
npx vitest run                                  # 12 passed
```

Results and the list of what is *not* verified: [`docs/TESTING_REPORT.md`](docs/TESTING_REPORT.md).

## Documentation

| Document | Purpose |
|---|---|
| [MASTER_VISION.md](docs/MASTER_VISION.md) | vision, scope, success measures |
| [ENGINEERING_AUDIT.md](docs/ENGINEERING_AUDIT.md) | analysis of the upstream repository, with evidence |
| [PRODUCT_REQUIREMENTS.md](docs/PRODUCT_REQUIREMENTS.md) | requirements and their real status |
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | system design, data flow, decisions |
| [IMPLEMENTATION_ROADMAP.md](docs/IMPLEMENTATION_ROADMAP.md) | what is done, blocked, and next |
| [AI_MODEL_CARD.md](docs/AI_MODEL_CARD.md) | model, measured metrics, failure analysis |
| [DATASET_DOCUMENTATION.md](docs/DATASET_DOCUMENTATION.md) | provenance, splits, licence status |
| [API_DOCUMENTATION.md](docs/API_DOCUMENTATION.md) | endpoints, schemas, error codes |
| [SECURITY_AND_PRIVACY.md](docs/SECURITY_AND_PRIVACY.md) | threat model and data handling |
| [THIRD_PARTY_NOTICES.md](docs/THIRD_PARTY_NOTICES.md) | reused code, dependencies, licences |
| [TESTING_REPORT.md](docs/TESTING_REPORT.md) | actual results and unverified areas |
| [DEPLOYMENT.md](docs/DEPLOYMENT.md) | setup, configuration, operations |
| [BRAND.md](docs/BRAND.md) | identity, colour, type, voice |

## Repository layout

```
backend/    FastAPI service, vision pipeline, model registry, training tooling, tests
frontend/   React + TypeScript landing site and recognition application
legacy/     upstream source, preserved verbatim under its MIT licence
docs/       the documentation set above
```

## Attribution

Built on `314Harsh/Sign-Language-Translator` (MIT, © 2025 314Harsh). The inherited
weights are reused unmodified; the preprocessing contract is preserved. Its frontend,
gesture-recognition ladder and training configuration were **not** reused — each was
found defective and the defects are documented. `legacy/` holds the original files so
the boundary is auditable. See [THIRD_PARTY_NOTICES.md](docs/THIRD_PARTY_NOTICES.md).

## Licence

MIT — see [LICENSE](LICENSE).

---

*A static-gesture recogniser, not a sign-language translator.*
