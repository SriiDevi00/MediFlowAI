"""Central configuration, thresholds, and design tokens for MediFlow AI."""

from __future__ import annotations

from pathlib import Path

APP_NAME = "MediFlow AI"
APP_TAGLINE = "AI-Powered Healthcare Medicine Supply Intelligence Platform"

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "mediflow.db"
SAMPLE_CSV_PATH = DATA_DIR / "sample_inventory.csv"

# Brand Color Palette (White, Dark Navy, Blue)
PALETTE = {
    "navy_dark": "#0B1F3A",
    "navy": "#102A43",
    "blue_primary": "#1D4ED8",
    "blue_bright": "#2563EB",
    "blue_soft": "#DBEAFE",
    "blue_tint": "#EFF6FF",
    "white": "#FFFFFF",
    "bg_canvas": "#F8FAFC",
    "border": "#E2E8F0",
    "text_primary": "#0F172A",
    "text_secondary": "#475569",
    "risk_critical": "#DC2626",
    "risk_high": "#EA580C",
    "risk_medium": "#D97706",
    "risk_low": "#0D9488",
    "risk_safe": "#16A34A",
}

# Operational & Safety Thresholds (Deterministic — never overridden by AI)
CRITICAL_DAYS_THRESHOLD = 5.0
HIGH_DAYS_THRESHOLD = 10.0
MEDIUM_DAYS_THRESHOLD = 21.0

EXPIRY_CRITICAL_DAYS = 30
EXPIRY_WATCH_DAYS = 60
MIN_POST_TRANSFER_SHELF_LIFE_DAYS = 7

TARGET_STOCK_COVER_DAYS = 30
PROCUREMENT_HORIZON_DAYS = 14

SIMULATION_DISCLAIMER = (
    "Simulation & Decision Support Notice: MediFlow AI operates on simulated "
    "healthcare supply-chain data. Predictions are not clinically validated, and "
    "approvals do not execute real-world medicine movements or purchase orders."
)

NAV_PAGES = [
    "Overview Dashboard",
    "Inventory Management",
    "Predictive Stockout Intelligence",
    "Medicine Expiry Intelligence",
    "Smart Resource Redistribution",
    "Intelligent Procurement Planning",
    "AI Decision Intelligence",
    "Approval Centre",
]
