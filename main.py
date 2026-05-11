"""
Agent 8: Explanation Agent
The last mile — transforms all technical agent outputs into:
  1. SOAP note for the clinician (with LLM token streaming)
  2. Patient-friendly plain-language explanation (grade 6, reading level gated, streaming)
  3. SHAP-style risk attribution from Digital Twin XGBoost models
  4. FHIR R4 Bundle of all generated resources

Port: 8009

Key design decisions:
  - Two completely separate LLM prompts (SOAP vs patient) — different tone + vocab
  - Both prompts stream tokens via astream_events() — mirrors diagnosis agent exactly
  - Reading level is a HARD GATE: FK grade > 8 → regenerate, max 2 retries (each re-streams)
  - Medical disclaimer always appended as template string — never LLM-dependent
  - FHIR Bundle assembles resources from ALL upstream agents
  - Risk attribution uses XGBoost get_score() from Digital Twin models
  - PostgreSQL persistence for all /explain and /stream calls
  - History endpoints mirror diagnosis agent history_router.py exactly
"""
import os
import sys
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import xgboost as xgb
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from soap_generator import generate_soap_note, MEDICAL_DISCLAIMER
from patient_writer import generate_patient_explanation
from fhir_bundler import build_fhir_bundle

from stream_endpoints import explanation_router as stream_router
import db



READMISSION_MODEL_PATH = Path("models/readmission_30d.json")
FEATURE_NAMES_PATH = Path("models/feature_names.json")

_risk_model:    Optional[xgb.XGBClassifier] = None
_feature_names: list[str] = []


# ── Request / Response models ──────────────────────────────────────────────────

class ExplanationRequest(BaseModel):
    patient_state:       dict
    consensus_output:    dict
    diagnosis_output:    Optional[dict] = None
    lab_output:          Optional[dict] = None
    imaging_output:      Optional[dict] = None
    drug_safety_output:  Optional[dict] = None
    digital_twin_output: Optional[dict] = None
    chief_complaint:     str = Field(default="Not specified")


class ExplanationResponse(BaseModel):
    clinician_output:      dict
    patient_output:        dict
    risk_attribution:      dict
    fhir_bundle:           dict
    reading_level_check:   dict
    consensus_status:      str
    human_review_required: bool


import logging
logger = logging.getLogger("explanation")

# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _risk_model, _feature_names

    # Load Digital Twin readmission model for feature attribution
    if READMISSION_MODEL_PATH.exists():
        try:
            _risk_model = xgb.XGBClassifier()
            _risk_model.load_model(str(READMISSION_MODEL_PATH))

            _feature_names = []

            if FEATURE_NAMES_PATH.exists():
                with open(FEATURE_NAMES_PATH) as f:
                    _feature_names = json.load(f)

            logger.info(
                f"✔ Explanation Agent: loaded risk model ({len(_feature_names)} features)"
            )

        except Exception as e:
            logger.error(f"✘ Risk model load failed: {e} — attribution disabled")

    else:
        logger.warning(
            f"⚠ Risk model not found at {READMISSION_MODEL_PATH}"
        )

    await db.init()      # ← PostgreSQL pool + table creation
    logger.info("  ✔  Explanation Agent started")

    yield

    await db.close()
    logger.info("  ✔  Explanation Agent shutdown")


app = FastAPI(
    title="MediTwin Explanation Agent",
    description=(
        "SOAP note (streamed), patient explanation (streamed, grade-6 gated), "
        "risk attribution, FHIR Bundle. History endpoints mirror Diagnosis Agent."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routers ────────────────────────────────────────────────────────────────────

app.include_router(stream_router)                                           # POST /stream

from history_router import router as history_router
app.include_router(history_router, prefix="/history", tags=["history"])    # GET /history/...


# ── Risk attribution helpers ───────────────────────────────────────────────────

_FEATURE_LABELS = {
    "age":                     lambda v: f"Age ({int(v)}y)",
    "gender_male":             lambda v: "Male sex" if v else "Female sex",
    "wbc":                     lambda v: f"WBC {v:.1f} ({'elevated' if v > 11 else 'normal'})",
    "creatinine":              lambda v: f"Creatinine {v:.1f} mg/dL ({'elevated' if v > 1.3 else 'normal'})",
    "albumin":                 lambda v: f"Albumin {v:.1f} g/dL ({'low' if v < 3.5 else 'normal'})",
    "crp":                     lambda v: f"CRP {v:.0f} mg/L ({'elevated' if v > 10 else 'normal'})",
    "comorbidity_count":       lambda v: f"Comorbidity burden ({int(v)} conditions)",
    "has_diabetes":            lambda v: "Diabetes mellitus (active)" if v else "No diabetes",
    "has_ckd":                 lambda v: "Chronic kidney disease" if v else "No CKD",
    "has_chf":                 lambda v: "Congestive heart failure" if v else "No CHF",
    "has_copd":                lambda v: "COPD" if v else "No COPD",
    "on_anticoagulant":        lambda v: "On anticoagulant therapy" if v else "Not anticoagulated",
    "critical_lab_count":      lambda v: f"{int(v)} critical lab value(s)",
    "med_count":               lambda v: f"Polypharmacy ({int(v)} medications)",
    "has_atrial_fibrillation": lambda v: "Atrial fibrillation" if v else "No atrial fibrillation",
    "on_steroid":              lambda v: "On corticosteroid therapy" if v else None,
}

_HIGH_RISK_FEATURES = {
    "age", "wbc", "creatinine", "crp", "comorbidity_count",
    "has_ckd", "has_chf", "has_copd", "critical_lab_count",
    "has_diabetes", "has_atrial_fibrillation",
}


def build_risk_attribution(
    digital_twin_output: Optional[dict],
    consensus_output:    dict,
) -> dict:
    """Build SHAP-style risk attribution using XGBoost feature importances."""
    if digital_twin_output and not digital_twin_output.get("mock", False):
        pre_computed = digital_twin_output.get("feature_attribution", [])
        if pre_computed:
            baseline     = digital_twin_output.get("simulation_summary", {}).get("baseline_risks", {})
            readmit_risk = baseline.get("readmission_30d", 0.0)
            return {
                "readmission_risk_explanation": (
                    f"Your 30-day readmission risk was estimated at {readmit_risk:.0%}. "
                    "The top contributing factors are listed below."
                ),
                "shap_style_breakdown": pre_computed,
                "model_note": (
                    "Attribution based on XGBoost feature importance (gain). "
                    "Models trained on synthetic data — for architecture demonstration."
                ),
            }

    if _risk_model and _feature_names:
        try:
            raw_scores    = _risk_model.get_booster().get_score(importance_type="gain")
            feat_importance = {}
            for feat_key, score in raw_scores.items():
                if feat_key.startswith("f"):
                    try:
                        idx = int(feat_key[1:])
                        if idx < len(_feature_names):
                            feat_importance[_feature_names[idx]] = float(score)
                    except ValueError:
                        pass
            top       = sorted(feat_importance.items(), key=lambda x: -x[1])[:5]
            max_score = max(v for _, v in top) if top else 1.0
            attributions = []
            for feat_name, score in top:
                label_fn  = _FEATURE_LABELS.get(feat_name)
                label     = label_fn(1) if label_fn else feat_name
                direction = "increases_risk" if feat_name in _HIGH_RISK_FEATURES else "neutral"
                norm      = round(score / max_score, 2)
                contrib   = f"+{norm:.2f}" if direction == "increases_risk" else f"±{norm:.2f}"
                attributions.append({
                    "feature":          label,
                    "contribution":     contrib,
                    "direction":        direction,
                    "importance_score": round(score, 2),
                })
            return {
                "readmission_risk_explanation": "Risk attribution based on XGBoost feature importance.",
                "shap_style_breakdown": attributions,
                "model_note": "Models trained on synthetic data — architecture demonstration only.",
            }
        except Exception as e:
            logger.error(f"  ✘  Risk attribution failed: {e}")

    return {
        "readmission_risk_explanation": "Risk attribution unavailable — Digital Twin models not loaded.",
        "shap_style_breakdown": [],
        "model_note": "Run digital_twin/train_models.py to enable risk attribution.",
    }


def extract_risk_flags(
    patient_state:       dict,
    drug_safety_output:  Optional[dict],
    lab_output:          Optional[dict],
) -> list[str]:
    """Extract key clinical risk flags for clinician summary."""
    flags = []
    for allergy in patient_state.get("allergies", []):
        sub = allergy.get("substance", "")
        sev = allergy.get("severity", "")
        if sub:
            flags.append(f"{sub} allergy ({sev})" if sev else f"{sub} allergy")
    if drug_safety_output:
        for flagged in drug_safety_output.get("flagged_medications", [])[:3]:
            flags.append(f"{flagged} — flagged by Drug Safety")
    if lab_output:
        for alert in lab_output.get("critical_alerts", [])[:2]:
            msg = alert.get("message", "")
            if msg:
                flags.append(msg[:70])
    return flags[:6]


# ── Main /explain endpoint ─────────────────────────────────────────────────────

@app.post("/explain", response_model=ExplanationResponse)
async def explain(request: ExplanationRequest) -> ExplanationResponse:
    """
    Generate complete MediTwin final output (synchronous JSON response).
    Use POST /stream for the SSE streaming version with live LLM tokens.
    """
    import uuid, time
    from db import save_explanation, ExplanationRecord

    request_id = str(uuid.uuid4())[:8]
    patient_id = request.patient_state.get("patient_id", "unknown")
    t0         = time.perf_counter()

    # ── 1. SOAP note ──────────────────────────────────────────────────────────
    try:
        soap = generate_soap_note(
            patient_state=request.patient_state,
            consensus_output=request.consensus_output,
            lab_output=request.lab_output,
            imaging_output=request.imaging_output,
            drug_safety_output=request.drug_safety_output,
            digital_twin_output=request.digital_twin_output,
            chief_complaint=request.chief_complaint,
        )
    except Exception as e:
        soap = {
            "subjective": f"Error generating SOAP: {e}",
            "objective":  "See individual agent outputs",
            "assessment": "Clinical review required" + MEDICAL_DISCLAIMER,
            "plan":       ["Physician review required"],
            "clinical_summary_one_liner": "Error in SOAP generation",
        }

    risk_flags = extract_risk_flags(
        request.patient_state, request.drug_safety_output, request.lab_output
    )
    clinician_output = {
        "soap_note":                  soap,
        "clinical_summary_one_liner": soap.get("clinical_summary_one_liner", ""),
        "risk_flags":                 risk_flags,
        "confidence_breakdown": {
            "overall":          request.consensus_output.get("aggregate_confidence", 0.0),
            "consensus_status": request.consensus_output.get("consensus_status", "UNKNOWN"),
            "conflict_count":   request.consensus_output.get("conflict_count", 0),
        },
    }

    # ── 2. Patient explanation ────────────────────────────────────────────────
    try:
        patient_dict, reading_stats = generate_patient_explanation(
            patient_state=request.patient_state,
            consensus_output=request.consensus_output,
            drug_safety_output=request.drug_safety_output,
            digital_twin_output=request.digital_twin_output,
            imaging_output=request.imaging_output,
        )
        patient_dict["reading_level_check"] = reading_stats
    except Exception as e:
        patient_dict  = {
            "condition_explanation":      "Your doctor will explain your condition.",
            "why_this_happened":          "Please ask your care team.",
            "what_happens_next":          "Your doctor has a plan for your care.",
            "what_to_expect":             ["Your care team will explain the next steps"],
            "important_for_you_to_know":  "Please speak with your nurse or doctor.",
            "when_to_call_the_nurse":     ["If you feel worse", "If you have questions"],
        }
        reading_stats = {"grade_level": 6.0, "acceptable": True, "error": str(e)}

    # ── 3. Risk attribution ───────────────────────────────────────────────────
    risk_attribution = build_risk_attribution(
        digital_twin_output=request.digital_twin_output,
        consensus_output=request.consensus_output,
    )

    # ── 4. FHIR Bundle ────────────────────────────────────────────────────────
    try:
        fhir_bundle = build_fhir_bundle(
            patient_id=patient_id,
            diagnosis_output=request.diagnosis_output,
            imaging_output=request.imaging_output,
            drug_safety_output=request.drug_safety_output,
            digital_twin_output=request.digital_twin_output,
        )
    except Exception as e:
        fhir_bundle = {"resourceType": "Bundle", "type": "collection", "entry": [], "error": str(e)}

    elapsed = int((time.perf_counter() - t0) * 1000)

    # ── Persist ────────────────────────────────────────────────────────────────
    await save_explanation(ExplanationRecord(
        request_id=request_id,
        patient_id=patient_id,
        chief_complaint=request.chief_complaint,
        consensus_status=request.consensus_output.get("consensus_status", "UNKNOWN"),
        final_diagnosis=request.consensus_output.get("final_diagnosis", ""),
        aggregate_confidence=request.consensus_output.get("aggregate_confidence", 0.0),
        human_review_required=request.consensus_output.get("human_review_required", False),
        soap_note=soap,
        patient_output=patient_dict,
        risk_attribution=risk_attribution,
        fhir_bundle_summary={
            "entry_count":    fhir_bundle.get("_entry_count", 0),
            "resource_types": fhir_bundle.get("_resource_types", []),
        },
        risk_flags=risk_flags,
        reading_grade_level=reading_stats.get("grade_level", 0.0),
        reading_acceptable=reading_stats.get("acceptable", True),
        reading_attempts=reading_stats.get("attempts", 1),
        source="explain",
        elapsed_ms=elapsed,
    ))

    return ExplanationResponse(
        clinician_output=clinician_output,
        patient_output=patient_dict,
        risk_attribution=risk_attribution,
        fhir_bundle=fhir_bundle,
        reading_level_check=reading_stats,
        consensus_status=request.consensus_output.get("consensus_status", "UNKNOWN"),
        human_review_required=request.consensus_output.get("human_review_required", False),
    )


# ── Health check ───────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {
        "status":              "healthy",
        "agent":               "explanation",
        "version":             "2.0.0",
        "risk_model_loaded":   _risk_model is not None,
        "features_loaded":     len(_feature_names),
        "reading_level_gate":  "FK grade ≤ 8 (max 2 retries)",
        "streaming_enabled":   True,
        "stream_endpoint":     "POST /stream",
        "db_available":        db.is_available(),
        "history_endpoint":    "GET /history/{patient_id}",
        "outputs":             ["soap_note", "patient_explanation", "risk_attribution", "fhir_bundle"],
    }


from fastapi import Request
from fastapi.responses import JSONResponse

@app.get("/.well-known/agent-card.json")
async def agent_card(request: Request):
    base_url = str(request.base_url).rstrip("/").replace("http://", "https://")
    return JSONResponse({
        "name": "MediTwin Explanation Agent",
        "description": (
            "Last-mile output generation agent for MediTwin AI (v2.0). Accepts all upstream "
            "agent outputs and produces four final deliverables: (1) a structured SOAP note "
            "for the clinician with risk flags and consensus confidence breakdown; "
            "(2) a patient-friendly plain-language explanation (Flesch-Kincaid grade 6, hard "
            "gated with up to 2 LLM regeneration retries); (3) SHAP-style XGBoost risk "
            "attribution from Digital Twin feature importances; (4) a complete FHIR R4 Bundle "
            "assembling Condition, DiagnosticReport, MedicationRequest, and CarePlan resources "
            "from all upstream agents. Both the SOAP note and patient explanation are LLM-token "
            "streamed via astream_events(). Medical disclaimer is always appended as a template "
            "string — never LLM-dependent. All results persisted to PostgreSQL."
        ),
        "version": "2.0.0",
        "url": base_url,
        "provider": {
            "organization": "MediTwin AI",
            "name": "Tayyab Hussain",
            "url": "https://github.com/hssn5667/explanation-agent"
        },
        "supportedInterfaces": [
            {
                "url": f"{base_url}/explain",
                "protocolBinding": "HTTP+JSON",
                "protocolVersion": "2.0",
                "description": (
                    "Blocking explanation — runs the full 4-step pipeline and returns a "
                    "complete ExplanationResponse with SOAP note, patient output, risk "
                    "attribution, and FHIR Bundle as a single JSON response."
                )
            },
            {
                "url": f"{base_url}/stream",
                "protocolBinding": "HTTP+SSE",
                "protocolVersion": "2.0",
                "description": (
                    "SSE streaming explanation — emits status/token/complete events in real "
                    "time, including per-token LLM streaming for both the SOAP note and the "
                    "patient explanation. Reading-level retry re-streams automatically."
                )
            }
        ],
        "capabilities": {
            "streaming": True,
            "pushNotifications": False,
            "stateTransitionHistory": True,
            "soapNoteGeneration": True,
            "patientExplanation": True,
            "readingLevelGate": True,
            "riskAttribution": True,
            "fhirBundle": True,
            "dualAudienceOutput": True,
            "llmFallback": True,
            "databasePersistence": True
        },
        "defaultInputModes": ["application/json"],
        "defaultOutputModes": ["application/json", "text/event-stream"],
        "skills": [
            {
                "id": "explain",
                "name": "Generate Clinical Explanation (Blocking)",
                "description": (
                    "Full 4-step output pipeline: (1) SOAP note generation — Gemini LLM with "
                    "clinician-tone prompt produces Subjective/Objective/Assessment/Plan "
                    "sections using PatientState, ConsensusOutput, Lab, Imaging, Drug Safety, "
                    "and Digital Twin outputs; (2) patient explanation — separate Gemini LLM "
                    "prompt in grade-6 vocabulary (condition_explanation, why_this_happened, "
                    "what_happens_next, what_to_expect, when_to_call_the_nurse), "
                    "Flesch-Kincaid grade hard-gated at ≤ 8 with up to 2 retries; "
                    "(3) risk attribution — uses Digital Twin pre-computed feature_attribution "
                    "if available, otherwise falls back to XGBoost get_score(importance_type='gain') "
                    "on the local readmission_30d model, normalised and labelled with clinical "
                    "display names; (4) FHIR R4 Bundle — assembles Condition (from Diagnosis "
                    "Agent), DiagnosticReport (from Imaging Agent), MedicationStatement (from "
                    "Drug Safety Agent), and CarePlan (from Digital Twin Agent) into a "
                    "collection Bundle with entry count and resource type metadata. Medical "
                    "disclaimer always appended as template string."
                ),
                "tags": ["soap-note", "patient-explanation", "fhir", "gemini", "risk-attribution",
                         "xgboost", "reading-level", "fk-grade", "dual-audience"],
                "inputModes": ["application/json"],
                "outputModes": ["application/json"]
            },
            {
                "id": "stream_explanation",
                "name": "Stream Clinical Explanation (SSE)",
                "description": (
                    "SSE streaming variant of explain. Emits ordered events: status (step "
                    "labels for each of the 4 pipeline steps), token (per-token LLM output "
                    "for SOAP note and patient explanation — two separate token streams), "
                    "and a final complete event containing the full ExplanationResponse. "
                    "Reading-level retry automatically re-streams the patient explanation "
                    "tokens if FK grade > 8. Includes graceful fallback to non-streaming "
                    "LLM invocation if astream_events fails."
                ),
                "tags": ["sse", "streaming", "soap", "patient", "gemini", "real-time",
                         "token-streaming", "reading-level-retry"],
                "inputModes": ["application/json"],
                "outputModes": ["text/event-stream"]
            },
            {
                "id": "get_explanation_history",
                "name": "Get Patient Explanation History",
                "description": (
                    "Returns paginated explanation records for a patient from PostgreSQL, "
                    "newest first. Each record includes SOAP note, patient output, risk "
                    "attribution, FHIR Bundle summary (entry count + resource types), "
                    "reading level stats (grade, acceptable, attempts), risk flags, "
                    "consensus status, aggregate confidence, and source endpoint "
                    "(explain/stream). Supports limit/offset pagination."
                ),
                "tags": ["history", "audit", "patient", "postgresql", "pagination"],
                "inputModes": ["application/json"],
                "outputModes": ["application/json"]
            },
            {
                "id": "get_explanation_stats",
                "name": "Get Patient Explanation Stats",
                "description": (
                    "Returns aggregate statistics across all explanation sessions for a "
                    "patient: total explanations, consensus status distribution, average "
                    "aggregate confidence, human review rate, average reading grade level, "
                    "reading retry rate, and first/latest session timestamps."
                ),
                "tags": ["stats", "analytics", "patient", "postgresql"],
                "inputModes": ["application/json"],
                "outputModes": ["application/json"]
            }
        ],
        "explanationConfig": {
            "outputs": {
                "clinician_output": {
                    "format": "SOAP note (Subjective / Objective / Assessment / Plan)",
                    "llmTone": "Clinical, precise, physician-to-physician",
                    "includes": ["clinical_summary_one_liner", "risk_flags", "confidence_breakdown"]
                },
                "patient_output": {
                    "format": "Plain-language patient letter",
                    "llmTone": "Simple, reassuring, grade-6 vocabulary",
                    "fields": ["condition_explanation", "why_this_happened", "what_happens_next",
                               "what_to_expect", "important_for_you_to_know", "when_to_call_the_nurse"],
                    "readingLevelGate": {
                        "metric": "Flesch-Kincaid Grade Level",
                        "maxGrade": 8,
                        "maxRetries": 2,
                        "fallback": "Hardcoded plain-text template"
                    }
                },
                "risk_attribution": {
                    "method": "XGBoost feature importance (gain), top-5 features",
                    "primarySource": "Digital Twin pre-computed feature_attribution",
                    "fallbackSource": "Local readmission_30d.json model via get_score()",
                    "disclaimer": "Models trained on synthetic data — architecture demonstration only"
                },
                "fhir_bundle": {
                    "resourceType": "Bundle (collection)",
                    "resources": ["Condition", "DiagnosticReport", "MedicationStatement", "CarePlan"],
                    "sources": ["Diagnosis Agent", "Imaging Agent", "Drug Safety Agent", "Digital Twin Agent"]
                }
            },
            "llmConfig": {
                "provider": "Google Gemini",
                "streamingPattern": "astream_events v2 (on_chat_model_stream)",
                "prompts": {
                    "soap_note": "Clinician-tone structured SOAP prompt",
                    "patient_explanation": "Grade-6 plain-language patient letter prompt"
                },
                "disclaimer": "MEDICAL_DISCLAIMER always appended as template string — never LLM-generated"
            },
            "safetyGuarantees": [
                "Medical disclaimer always appended as static template — never omitted",
                "Reading level hard-gated at FK ≤ 8 with regeneration",
                "SOAP note falls back to error template if LLM fails — never returns empty",
                "FHIR Bundle returns empty collection on failure — never crashes the response"
            ]
        }
    })
