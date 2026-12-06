"""Gemini-powered Decision Intelligence with reliable deterministic fallback.

Safety principle: All quantities, safety buffers, expiry gates, and reorder dates are
computed deterministically prior to calling this module. AI explanations strictly
interpret those validated metrics and never modify or override safety thresholds.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import pandas as pd


@dataclass
class IntelligenceBriefing:
    """Structured explanation payload returned to the UI."""

    mode_label: str
    used_gemini: bool
    executive_summary: str
    shortage_explanation: str
    expiry_explanation: str
    procurement_explanation: str


class DecisionIntelligenceEngine:
    """Generates plain-language supply-chain briefings using Gemini or deterministic logic."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
    ) -> None:
        resolved_key = (api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()
        self._api_key = resolved_key
        self.model_name = (model_name or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")).strip()

    @property
    def is_gemini_configured(self) -> bool:
        return bool(self._api_key)

    def _build_snapshot_context(
        self,
        stockout_df: pd.DataFrame,
        expiry_df: pd.DataFrame,
        redistribution_proposals: list[dict],
        procurement_df: pd.DataFrame,
    ) -> str:
        """Build a concise, de-identified supply-chain summary for grounding explanations."""
        critical_stockouts = stockout_df[stockout_df["risk_level"].isin(["Critical", "High"])].head(6)
        at_risk_expiry = expiry_df[
            expiry_df["expiry_risk"].isin(["Expired", "Critical", "High"])
        ].head(6)
        active_proc = procurement_df[procurement_df["recommended_order_qty"] > 0].head(6)

        lines = [
            f"Total tracked facility-medicine pairs: {len(stockout_df)}",
            f"Critical/High stockout alerts: {len(stockout_df[stockout_df['risk_level'].isin(['Critical', 'High'])])}",
            f"Batches at expiry/wastage risk: {len(expiry_df[expiry_df['expiry_risk'].isin(['Expired', 'Critical', 'High'])])}",
            f"Total projected wastage value ($): {expiry_df['estimated_wastage_value'].sum():.2f}",
            f"Safe redistribution proposals: {len(redistribution_proposals)}",
            f"Total recommended procurement spend ($): {procurement_df['estimated_order_cost'].sum():.2f}",
            "",
            "TOP SHORTAGE RISKS:",
        ]
        for _, r in critical_stockouts.iterrows():
            lines.append(
                f"- {r['medicine_name']} at {r['facility_name']}: {r['usable_qty']} {r['unit']} "
                f"({r['days_until_stockout']}d left, risk={r['risk_level']}, trend={r['demand_trend_pct']}%)"
            )

        lines.append("\nTOP EXPIRY / WASTAGE RISKS:")
        for _, r in at_risk_expiry.iterrows():
            lines.append(
                f"- {r['medicine_name']} batch {r['batch_number']} at {r['facility_name']}: "
                f"{r['projected_wastage_units']} {r['unit']} at wastage risk "
                f"(${r['estimated_wastage_value']:.2f}), {r['days_to_expiry']}d to expiry ({r['expiry_risk']})"
            )

        lines.append("\nTOP SAFE REDISTRIBUTION PROPOSALS:")
        for p in redistribution_proposals[:5]:
            lines.append(
                f"- Move {p['quantity']} {p['unit']} of {p['medicine_name']} from "
                f"{p['source_facility']} to {p['destination_facility']} "
                f"(saves ${p['wastage_saved_value']:.2f} wastage, {p['transport_lead_time_days']}d transit)"
            )

        lines.append("\nTOP PROCUREMENT RECOMMENDATIONS:")
        for _, r in active_proc.iterrows():
            lines.append(
                f"- Order {r['recommended_order_qty']} {r['unit']} of {r['medicine_name']} for "
                f"{r['facility_name']} by {r['suggested_reorder_date']} (${r['estimated_order_cost']:.2f})"
            )

        return "\n".join(lines)

    def _call_gemini(self, prompt: str) -> Optional[str]:
        """Call Gemini API safely; return None on any configuration or runtime failure."""
        if not self._api_key:
            return None
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=self._api_key)
            response = client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=(
                        "You are MediFlow AI Decision Intelligence, a healthcare supply-chain "
                        "advisor. Explain the provided deterministic inventory, stockout, expiry, "
                        "redistribution, and procurement metrics in clear, plain operational language. "
                        "Strict rules: (1) Never alter, contradict, or invent quantities, dates, or "
                        "safety stock rules; (2) Never give patient-level clinical advice; "
                        "(3) Keep responses concise, structured, and actionable for pharmacy teams."
                    ),
                    temperature=0.2,
                    max_output_tokens=700,
                ),
            )
            text = getattr(response, "text", None)
            return text.strip() if text else None
        except Exception:
            return None

    def generate_briefing(
        self,
        stockout_df: pd.DataFrame,
        expiry_df: pd.DataFrame,
        redistribution_proposals: list[dict],
        procurement_df: pd.DataFrame,
    ) -> IntelligenceBriefing:
        """Produce a complete operational briefing (Gemini-enhanced or deterministic fallback)."""
        det = self._deterministic_briefing(
            stockout_df, expiry_df, redistribution_proposals, procurement_df
        )

        if not self.is_gemini_configured:
            return det

        snapshot = self._build_snapshot_context(
            stockout_df, expiry_df, redistribution_proposals, procurement_df
        )
        prompt = (
            "Based strictly on the deterministic MediFlow AI supply snapshot below, write four "
            "concise sections separated by exact headers:\n"
            "### EXECUTIVE SUMMARY\n"
            "### SHORTAGE EXPLANATION\n"
            "### EXPIRY & REDISTRIBUTION\n"
            "### PROCUREMENT GUIDANCE\n\n"
            f"SNAPSHOT:\n{snapshot}"
        )
        ai_text = self._call_gemini(prompt)
        if not ai_text:
            return IntelligenceBriefing(
                mode_label="Deterministic Intelligence Mode (Gemini Unavailable — Safe Fallback Active)",
                used_gemini=False,
                executive_summary=det.executive_summary,
                shortage_explanation=det.shortage_explanation,
                expiry_explanation=det.expiry_explanation,
                procurement_explanation=det.procurement_explanation,
            )

        sections = self._parse_sections(ai_text)
        return IntelligenceBriefing(
            mode_label=f"Gemini AI Active ({self.model_name}) — Grounded in Deterministic Calculations",
            used_gemini=True,
            executive_summary=sections.get("EXECUTIVE SUMMARY", det.executive_summary),
            shortage_explanation=sections.get("SHORTAGE EXPLANATION", det.shortage_explanation),
            expiry_explanation=sections.get("EXPIRY & REDISTRIBUTION", det.expiry_explanation),
            procurement_explanation=sections.get("PROCUREMENT GUIDANCE", det.procurement_explanation),
        )

    @staticmethod
    def _parse_sections(text: str) -> dict[str, str]:
        sections: dict[str, str] = {}
        current_key: Optional[str] = None
        buffer: list[str] = []
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("###"):
                if current_key is not None:
                    sections[current_key] = "\n".join(buffer).strip()
                current_key = stripped.lstrip("#").strip().upper()
                buffer = []
            else:
                buffer.append(line)
        if current_key is not None:
            sections[current_key] = "\n".join(buffer).strip()
        return sections

    def _deterministic_briefing(
        self,
        stockout_df: pd.DataFrame,
        expiry_df: pd.DataFrame,
        redistribution_proposals: list[dict],
        procurement_df: pd.DataFrame,
    ) -> IntelligenceBriefing:
        """Deterministic plain-language narratives requiring zero external API calls."""
        crit_cnt = int((stockout_df["risk_level"] == "Critical").sum()) if not stockout_df.empty else 0
        high_cnt = int((stockout_df["risk_level"] == "High").sum()) if not stockout_df.empty else 0
        exp_risk_df = (
            expiry_df[expiry_df["expiry_risk"].isin(["Expired", "Critical", "High"])]
            if not expiry_df.empty
            else pd.DataFrame()
        )
        total_wastage_val = float(expiry_df["estimated_wastage_value"].sum()) if not expiry_df.empty else 0.0
        redist_saved = sum(float(p.get("wastage_saved_value", 0.0)) for p in redistribution_proposals)
        active_orders = (
            procurement_df[procurement_df["recommended_order_qty"] > 0]
            if not procurement_df.empty
            else pd.DataFrame()
        )
        total_proc_cost = float(active_orders["estimated_order_cost"].sum()) if not active_orders.empty else 0.0

        exec_summary = (
            f"Across the network, **{crit_cnt} critical** and **{high_cnt} high-risk** medicine "
            f"stockout alerts require timely action, while **{len(exp_risk_df)} batch(es)** face "
            f"expiry or wastage exposure totaling **${total_wastage_val:,.2f}**. "
            f"MediFlow AI identified **{len(redistribution_proposals)} safe inter-facility transfer(s)** "
            f"that can recover **${redist_saved:,.2f}** in potential wastage while protecting source safety "
            f"buffers, alongside **{len(active_orders)} targeted supplier purchase order(s)** "
            f"estimated at **${total_proc_cost:,.2f}**."
        )

        # Shortage narrative
        top_short = stockout_df[stockout_df["risk_level"].isin(["Critical", "High"])].head(4)
        if top_short.empty:
            shortage_text = (
                "No facilities are currently in Critical or High stockout risk. All tracked "
                "essential medicines maintain adequate days-of-cover above minimum thresholds."
            )
        else:
            bullets = []
            for _, row in top_short.iterrows():
                bullets.append(
                    f"- **{row['medicine_name']}** at **{row['facility_name']}** ({row['risk_level']}): "
                    f"{row['risk_reason']}"
                )
            shortage_text = (
                "Shortage risks arise when usable non-expired stock falls below minimum thresholds "
                "or covers fewer days than supplier replenishment lead time:\n" + "\n".join(bullets)
            )

        # Expiry & redistribution narrative
        if exp_risk_df.empty and not redistribution_proposals:
            expiry_text = "All active batches are projected to be consumed safely before expiry."
        else:
            exp_bullets = []
            for _, row in exp_risk_df.head(3).iterrows():
                exp_bullets.append(
                    f"- **{row['medicine_name']}** (Batch `{row['batch_number']}` at {row['facility_name']}): "
                    f"{row['recommended_action']}"
                )
            redist_line = (
                f"\n\n**Safe Redistribution Impact:** {len(redistribution_proposals)} proposed transfer(s) "
                "route surplus near-expiry stock to shortage sites only when post-transit shelf life "
                "exceeds 7 days and the sending facility retains its full minimum + safety buffer."
                if redistribution_proposals
                else ""
            )
            expiry_text = "\n".join(exp_bullets) + redist_line

        # Procurement narrative
        if active_orders.empty:
            proc_text = (
                "All facilities remain above their calculated reorder points after accounting for "
                "proposed internal redistributions. No immediate external purchase orders are needed."
            )
        else:
            proc_bullets = []
            for _, row in active_orders.head(4).iterrows():
                proc_bullets.append(
                    f"- **{row['medicine_name']}** ({row['facility_name']}): Order "
                    f"**{int(row['recommended_order_qty']):,} {row['unit']}** by "
                    f"**{row['suggested_reorder_date']}** (~${row['estimated_order_cost']:,.2f}). "
                    f"{row['procurement_rationale']}"
                )
            proc_text = (
                "Recommended purchases restore 30-day target coverage plus safety stock after "
                "crediting safe internal transfers:\n" + "\n".join(proc_bullets)
            )

        return IntelligenceBriefing(
            mode_label="Deterministic Intelligence Mode (Offline / No API Key Required)",
            used_gemini=False,
            executive_summary=exec_summary,
            shortage_explanation=shortage_text,
            expiry_explanation=expiry_text,
            procurement_explanation=proc_text,
        )

    def answer_question(
        self,
        question: str,
        stockout_df: pd.DataFrame,
        expiry_df: pd.DataFrame,
        redistribution_proposals: list[dict],
        procurement_df: pd.DataFrame,
    ) -> tuple[str, bool]:
        """Answer an operator question grounded strictly in the current deterministic data."""
        cleaned_q = (question or "").strip()
        if not cleaned_q:
            return "Please enter a question about facility stockouts, expiry risks, transfers, or procurement.", False

        snapshot = self._build_snapshot_context(
            stockout_df, expiry_df, redistribution_proposals, procurement_df
        )

        if self.is_gemini_configured:
            prompt = (
                f"Operator question: {cleaned_q}\n\n"
                "Answer concisely using only the verified deterministic snapshot below. "
                "If a detail is not in the snapshot, say so clearly.\n\n"
                f"SNAPSHOT:\n{snapshot}"
            )
            ai_ans = self._call_gemini(prompt)
            if ai_ans:
                return ai_ans, True

        # Deterministic keyword-aware fallback Q&A
        q_lower = cleaned_q.lower()
        matched_rows = stockout_df[
            stockout_df["medicine_name"].str.lower().apply(lambda m: any(tok in m for tok in q_lower.split() if len(tok) > 3))
            | stockout_df["facility_name"].str.lower().apply(lambda f: any(tok in f for tok in q_lower.split() if len(tok) > 3))
        ]

        if not matched_rows.empty:
            lines = ["Based on current deterministic supply calculations:"]
            for _, r in matched_rows.head(5).iterrows():
                lines.append(
                    f"- **{r['medicine_name']}** at **{r['facility_name']}**: {r['usable_qty']:,} {r['unit']} "
                    f"usable ({r['days_until_stockout']:.1f} days cover, risk: **{r['risk_level']}**). {r['risk_reason']}"
                )
            matching_transfers = [
                p for p in redistribution_proposals
                if p["medicine_name"].lower() in q_lower
                or p["destination_facility"].lower() in q_lower
                or p["source_facility"].lower() in q_lower
                or any(tok in p["medicine_name"].lower() for tok in q_lower.split() if len(tok) > 3)
            ]
            if matching_transfers:
                lines.append("\nRelevant safe redistribution proposals:")
                for p in matching_transfers[:3]:
                    lines.append(
                        f"- Transfer **{p['quantity']:,} {p['unit']}** of {p['medicine_name']} from "
                        f"{p['source_facility']} -> {p['destination_facility']} ({p['transport_lead_time_days']}d transit)."
                    )
            return "\n".join(lines), False

        if any(w in q_lower for w in ("expir", "wast", "batch", "quarantine")):
            exp_sub = expiry_df[expiry_df["expiry_risk"].isin(["Expired", "Critical", "High"])].head(5)
            if exp_sub.empty:
                return "No batches currently show critical or high expiry wastage risk.", False
            lines = ["Top batches facing expiry or wastage risk:"]
            for _, r in exp_sub.iterrows():
                lines.append(
                    f"- **{r['medicine_name']}** (`{r['batch_number']}` at {r['facility_name']}): "
                    f"{r['days_to_expiry']}d remaining, {r['projected_wastage_units']:,} {r['unit']} "
                    f"at wastage risk (${r['estimated_wastage_value']:,.2f}). {r['recommended_action']}"
                )
            return "\n".join(lines), False

        if any(w in q_lower for w in ("procure", "order", "buy", "reorder", "purchase")):
            proc_sub = procurement_df[procurement_df["recommended_order_qty"] > 0].head(5)
            if proc_sub.empty:
                return "No immediate procurement orders are triggered within the 14-day horizon.", False
            lines = ["Priority procurement recommendations:"]
            for _, r in proc_sub.iterrows():
                lines.append(
                    f"- **{r['medicine_name']}** for **{r['facility_name']}**: Order **{int(r['recommended_order_qty']):,} {r['unit']}** "
                    f"by **{r['suggested_reorder_date']}** (~${r['estimated_order_cost']:,.2f})."
                )
            return "\n".join(lines), False

        # General network summary fallback
        det = self._deterministic_briefing(
            stockout_df, expiry_df, redistribution_proposals, procurement_df
        )
        return f"{det.executive_summary}\n\n{det.shortage_explanation}", False
