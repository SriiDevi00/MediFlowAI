# MediFlow AI

**AI-Powered Healthcare Medicine Supply Intelligence Platform**

MediFlow AI is a working MVP designed to predict essential medicine shortages, detect expiry wastage risk across batches, recommend safe inter-facility stock redistribution, plan procurement orders, and provide plain-language operational explanations with human-in-the-loop approval.

> **Simulation & Decision Support Notice:** MediFlow AI uses simulated healthcare supply-chain data for demonstration and planning support. Outputs are not clinically validated, contain no real patient information, and approvals do not execute real-world medicine movements or purchase orders.

---

## Core Capabilities (Modules A–H)

| Module | Purpose |
| --- | --- |
| **A. Overview Dashboard** | KPI cards for facilities, medicines, low stock, predicted stockouts, expiry risk, interactive Plotly charts, and facility-level health summaries. |
| **B. Inventory Management** | Multi-facility batch inventory viewer with search/filters plus validated forms to add or update medicine batches in SQLite. |
| **C. Predictive Stockout Intelligence** | Uses usable (non-expired) stock, 30-day consumption history, and `scikit-learn` Ridge demand trend modeling to predict stockout dates, risk tiers, and plain-language reasons. |
| **D. Medicine Expiry Intelligence** | FEFO (First-Expired, First-Out) batch consumption queue modeling to estimate units consumed before expiry, preventable wastage, and prioritized actions. |
| **E. Smart Resource Redistribution** | Deterministic matching from surplus near-expiry batches to shortage facilities while respecting source minimum + safety stock, transit lead times, and >7-day post-transit shelf-life rules. |
| **F. Intelligent Procurement Planning** | Calculates reorder points, 30-day target coverage, internal transfer offsets, recommended purchase quantities, and suggested reorder dates. |
| **G. AI Decision Intelligence** | Integrates the Gemini API (`google-genai`) when configured and automatically falls back to a full deterministic explanation engine offline. AI never overrides deterministic safety thresholds. |
| **H. Approval Centre** | Human-in-the-loop review queue to approve or reject simulated redistribution and procurement proposals with an audit log. |

---

## Project Structure

```text
MediFlowAI/
├── app.py                          # Main Streamlit application entrypoint
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
├── .env.example                    # Optional Gemini configuration template
├── data/
│   ├── sample_inventory.csv        # Sample multi-facility medicine batch dataset
│   └── mediflow.db                 # Local SQLite database (auto-created on startup)
├── mediflow/
│   ├── config.py                   # Palette, thresholds, constants, disclaimers
│   ├── database.py                 # SQLite schema, CRUD, seeding, proposal persistence
│   ├── seed_data.py                # Realistic simulated facilities, batches & 30d history
│   ├── validation.py               # Input validation and date parsing
│   ├── analytics/
│   │   ├── stockout.py             # Stockout risk & scikit-learn Ridge demand forecasting
│   │   ├── expiry.py               # FEFO expiry consumability & wastage estimation
│   │   ├── redistribution.py       # Safety-checked inter-facility transfer matching
│   │   └── procurement.py          # Reorder point & purchase quantity planner
│   ├── ai/
│   │   └── decision_engine.py      # Gemini API integration + deterministic fallback
│   └── ui/
│       ├── styles.py               # White / dark navy / blue theme & KPI components
│       ├── components.py           # Interactive Plotly chart builders
│       └── pages.py                # Views for Modules A–H
└── tests/
    └── test_mediflow.py            # Automated pytest verification suite
```

---

## Quick Start (Windows PowerShell)

1. **Navigate to the project directory:**
   ```powershell
   cd C:\Users\hp\Documents\MediFlowAI
   ```

2. **Install dependencies:**
   ```powershell
   python -m pip install -r requirements.txt
   ```

3. **(Optional) Configure Gemini API key:**
   The app works fully offline without an API key. To enable Gemini explanations, either enter your key in the sidebar at runtime or copy `.env.example` to `.env` and set `GEMINI_API_KEY`:
   ```powershell
   Copy-Item .env.example .env
   ```

4. **Run the MediFlow AI web application:**
   ```powershell
   python -m streamlit run app.py
   ```

5. **Run the automated test suite:**
   ```powershell
   python -m pytest -v
   ```
