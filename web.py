import io
import re
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# --- PAGE CONFIGURATION & CSS ---
st.set_page_config(page_title="AutoMed Nexus | Next-Gen AI", layout="wide", page_icon="🧬")

st.markdown("""
    <style>
    .title-glow {font-size:32px; font-weight: 900; color: #00e6ff; text-shadow: 0 0 10px #00e6ff;}
    .terminal-box {background-color: #050505; color: #00ff41; font-family: monospace; padding: 15px; border-radius: 10px; border: 1px solid #00ff41; white-space: pre-wrap;}

    /* Custom High-Tech Alert Boxes */
    .risk-high {color: #ff003c; font-size: 26px; font-weight: bold; text-shadow: 0 0 5px #ff003c; padding: 10px; border: 2px solid #ff003c; border-radius: 8px;}
    .risk-moderate {color: #ffb000; font-size: 26px; font-weight: bold; text-shadow: 0 0 5px #ffb000; padding: 10px; border: 2px solid #ffb000; border-radius: 8px;}
    .risk-low {color: #00ff41; font-size: 26px; font-weight: bold; text-shadow: 0 0 5px #00ff41; padding: 10px; border: 2px solid #00ff41; border-radius: 8px;}

    /* Bypassing Streamlit Default Warnings */
    .alert-red {background-color: rgba(255, 0, 0, 0.15); border-left: 6px solid #ff0000; padding: 15px; margin-top: 10px; border-radius: 4px;}
    .alert-amber {background-color: rgba(255, 176, 0, 0.12); border-left: 6px solid #ffb000; padding: 15px; margin-top: 10px; border-radius: 4px;}
    .alert-green {background-color: rgba(0, 255, 0, 0.1); border-left: 6px solid #00ff00; padding: 15px; margin-top: 10px; border-radius: 4px;}
    </style>
""", unsafe_allow_html=True)

# CLINICAL CONSTANTS
# Thresholds follow SIRS (ACCP/SCCM), qSOFA (Sepsis-3, 2016) and the
# Surviving Sepsis Campaign (SSC) International Guidelines 2026.
DEFAULTS = {"hr": 85, "sbp": 120, "temp": 37.0, "rr": 16, "wbc": 7500, "lactate": 1.0, "altered": False}

# key: (min, max, type)
RANGES = {
    "hr": (30, 200, int),
    "sbp": (50, 220, int),
    "temp": (32.0, 43.0, float),
    "rr": (6, 50, int),
    "wbc": (500, 40000, int),
    "lactate": (0.5, 15.0, float),
}

LABELS = {
    "hr": "Heart Rate (bpm)",
    "sbp": "Systolic BP (mmHg)",
    "temp": "Temperature (°C)",
    "rr": "Respiratory Rate (breaths/min)",
    "wbc": "WBC Count (cells/µL)",
    "lactate": "Serum Lactate (mmol/L)",
    "altered": "Altered Mental Status",
}

GUIDELINE_NOTE = ("Decision support only, based on the Surviving Sepsis Campaign 2026 guidelines and Sepsis-3 criteria. "
                  "Final diagnosis, drug choice and doses must be decided by the treating clinician using local protocols.")



# REPORT / PRESCRIPTION READING

def extract_text(uploaded_file):
    """Return (text, error_message) from an uploaded PDF, image or text file."""
    name = uploaded_file.name.lower()
    data = uploaded_file.getvalue()

    if name.endswith(".txt"):
        return data.decode("utf-8", errors="ignore"), None

    if name.endswith(".pdf"):
        try:
            from pypdf import PdfReader
        except ImportError:
            return "", "Reading PDFs requires the 'pypdf' package. Install it with: pip install pypdf"
        reader = PdfReader(io.BytesIO(data))
        text = "\n".join((page.extract_text() or "") for page in reader.pages)
        if not text.strip():
            return "", ("No readable text was found in this PDF (it is probably a scanned image). "
                        "Upload a photo (JPG/PNG) of the report instead.")
        return text, None

    # Images (JPG / PNG) -> OCR
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return "", ("Reading images requires OCR. Install with: pip install pytesseract pillow, "
                    "and install the Tesseract OCR engine on your computer.")
    try:
        image = Image.open(io.BytesIO(data))
        return pytesseract.image_to_string(image), None
    except Exception as exc:
        return "", f"OCR failed ({exc}). Make sure the Tesseract OCR engine is installed and added to PATH."


def parse_report(text):
    """Find vital signs and lab values in free report text. Returns {key: value}."""
    t = text.replace("°", " ").replace("º", " ")
    # Remove unit multipliers such as "x10^3/uL" or "×10⁹/L" so they are not read as values
    t = re.sub(r"[x×*]\s*10\s*(\^|\*\*)?\s*[39³⁹]", " ", t, flags=re.IGNORECASE)
    sep = r"[^\d]{0,25}?"  # label-to-value gap, e.g. " (bpm): "
    found = {}

    m = re.search(r"(?:heart\s*rate|pulse(?:\s*rate)?|\bHR\b)" + sep + r"(\d{2,3})\b", t, re.IGNORECASE)
    if m:
        found["hr"] = float(m.group(1))

    m = (re.search(r"(?:\bBP\b|blood\s*pressure)" + sep + r"(\d{2,3})\s*/\s*\d{2,3}", t, re.IGNORECASE)
         or re.search(r"(?:systolic(?:\s*BP)?|\bSBP\b)" + sep + r"(\d{2,3})\b", t, re.IGNORECASE))
    if m:
        found["sbp"] = float(m.group(1))

    m = re.search(r"\btemp(?:erature)?\b" + sep + r"(\d{2,3}(?:\.\d+)?)", t, re.IGNORECASE)
    if m:
        value = float(m.group(1))
        if value > 45:  # reported in Fahrenheit
            value = (value - 32) * 5 / 9
        found["temp"] = round(value, 1)

    m = re.search(r"(?:resp(?:iratory)?\.?\s*rate|\bRR\b)" + sep + r"(\d{1,2})\b", t, re.IGNORECASE)
    if m:
        found["rr"] = float(m.group(1))

    m = re.search(r"(?:\bWBC\b|\bTLC\b|white\s*blood\s*cells?|total\s*leu[ck]ocyte\s*count|leu[ck]ocytes?)"
                  + sep + r"(\d[\d,]*(?:\.\d+)?)", t, re.IGNORECASE)
    if m:
        value = float(m.group(1).replace(",", ""))
        if value < 200:  # reported as x10^3/µL or x10^9/L
            value *= 1000
        found["wbc"] = value

    m = re.search(r"(?:lactate|lactic\s*acid)" + sep + r"(\d+(?:\.\d+)?)\s*(mmol|mg)?", t, re.IGNORECASE)
    if m:
        value = float(m.group(1))
        unit = (m.group(2) or "").lower()
        if unit == "mg" or (not unit and value > 20):  # mg/dL -> mmol/L
            value = value / 9.01
        found["lactate"] = round(value, 1)

    m = re.search(r"\bGCS\b" + sep + r"(\d{1,2})\b", t, re.IGNORECASE)
    if m and 3 <= int(m.group(1)) <= 15:
        found["altered"] = int(m.group(1)) < 15
    else:
        for km in re.finditer(r"(confus\w*|disorient\w*|altered\s+(?:mental|sensorium|consciousness)\w*|"
                              r"drows\w*|obtunded|letharg\w*|unresponsive)", t, re.IGNORECASE):
            before = t[max(0, km.start() - 20):km.start()].lower()
            if not re.search(r"\b(no|not|denies|without|nil)\b", before):
                found["altered"] = True
                break
    return found


def apply_values(found):
    """Clamp extracted values to the slider ranges and write them into the widget state."""
    rows = []
    for key, value in found.items():
        if key == "altered":
            st.session_state[key] = bool(value)
            rows.append({"Parameter": LABELS[key], "From report": "Yes" if value else "No", "Applied": "Yes" if value else "No"})
            continue
        lo, hi, cast = RANGES[key]
        applied = min(max(value, lo), hi)
        if key == "wbc":
            applied = int(round(applied / 100.0) * 100)
        elif cast is float:
            applied = round(float(applied), 1)
        else:
            applied = int(round(applied))
        st.session_state[key] = applied
        note = "" if applied == round(value, 1) or key == "wbc" else " (clipped to slider range)"
        rows.append({"Parameter": LABELS[key], "From report": f"{value:g}", "Applied": f"{applied}{note}"})
    return rows



# CLINICAL ASSESSMENT ENGINE

def _ramp(x, start, full):
    """0 at `start`, 1 at `full` (works for rising or falling scales)."""
    return float(np.clip((x - start) / (full - start), 0.0, 1.0))


def assess_patient(hr, sbp, temp, rr, wbc, lactate, altered):
    # --- SIRS (2 or more = SIRS positive) ---
    sirs = []
    if temp > 38.0 or temp < 36.0:
        sirs.append("⚠️ Temp abnormal (>38°C or <36°C)")
    if hr > 90:
        sirs.append("⚠️ Tachycardia (HR > 90)")
    if rr > 20:
        sirs.append("⚠️ Tachypnea (RR > 20)")
    if wbc > 12000 or wbc < 4000:
        sirs.append("⚠️ WBC abnormal (>12k or <4k)")

    # --- qSOFA (Sepsis-3): RR >= 22, altered mentation, SBP <= 100 ---
    qsofa = []
    if rr >= 22:
        qsofa.append("RR ≥ 22")
    if altered:
        qsofa.append("Altered mentation")
    if sbp <= 100:
        qsofa.append("SBP ≤ 100")

    hypotension = sbp < 90                 # proxy for MAP < 65 mmHg
    hyperlactatemia = lactate > 2.0
    severe_hypoperfusion = lactate >= 4.0
    shock_pattern = (hypotension and hyperlactatemia) or severe_hypoperfusion
    organ_dysfunction = len(qsofa) >= 2 or hypotension or hyperlactatemia or altered

    # --- Risk tier ---
    if shock_pattern or len(qsofa) >= 2 or (len(sirs) >= 2 and organ_dysfunction):
        tier = "High"
        phenotype = ("Possible Septic Shock / Sepsis-Induced Hypoperfusion" if shock_pattern
                     else "Probable Sepsis with Organ Dysfunction")
        band = (70, 99)
    elif len(sirs) >= 2 or len(qsofa) == 1 or hyperlactatemia or altered:
        tier = "Moderate"
        phenotype = ("SIRS Positive - Possible Sepsis, Rapid Assessment Needed" if len(sirs) >= 2
                     else "Early Warning Signs - Possible Sepsis, Rapid Assessment Needed")
        band = (30, 69)
    else:
        tier = "Low"
        phenotype = "Stable - Sepsis Unlikely on Current Data"
        band = (1, 29)

    # --- Continuous physiological burden -> percentage inside the tier band ---
    burden = (
        1.0 * _ramp(hr, 85, 140) + 0.8 * _ramp(hr, 50, 35)
        + 2.0 * _ramp(sbp, 115, 70)
        + 1.0 * _ramp(temp, 37.3, 40.5) + 1.5 * _ramp(temp, 36.5, 34.0)
        + 1.5 * _ramp(rr, 18, 35)
        + 1.0 * _ramp(wbc, 10000, 25000) + 1.2 * _ramp(wbc, 4500, 1000)
        + 2.5 * _ramp(lactate, 1.5, 6.0)
        + 2.0 * (1.0 if altered else 0.0)
    )
    severity = 1.0 - np.exp(-burden / 3.0)
    risk = int(round(band[0] + (band[1] - band[0]) * severity))

    return {
        "hr": hr, "sbp": sbp, "temp": temp, "rr": rr, "wbc": wbc, "lactate": lactate, "altered": altered,
        "sirs": sirs, "qsofa": qsofa, "tier": tier, "phenotype": phenotype, "risk": risk,
        "hypotension": hypotension, "hyperlactatemia": hyperlactatemia,
        "severe_hypoperfusion": severe_hypoperfusion, "shock": shock_pattern,
    }



# TREATMENT PLAN ENGINE (SSC 2026)

def finding_specific_notes(a):
    notes = []
    if a["temp"] >= 40.0:
        notes.append("**Hyperpyrexia (≥40°C):** active cooling and paracetamol; also consider non-infectious causes "
                     "(heat stroke, drug reaction, neuroleptic malignant syndrome, thyroid storm).")
    elif a["temp"] > 38.0:
        notes.append("**Fever:** paracetamol for comfort. Fever alone is not an indication for antibiotics "
                     "without other evidence of infection.")
    if a["temp"] < 36.0:
        notes.append("**Hypothermia:** linked to worse outcomes in sepsis. Start active warming and check blood glucose.")
    if a["hr"] < 50:
        notes.append("**Bradycardia:** unusual in sepsis. Get an ECG, review rate-limiting drugs (beta-blockers, "
                     "calcium-channel blockers, digoxin) and look for conduction block.")
    elif a["hr"] > 130:
        notes.append("**Marked tachycardia:** get an ECG to exclude arrhythmia (e.g. atrial fibrillation). Treat the "
                     "cause (fever, hypovolaemia, pain). Beta-blockers are not recommended to treat septic shock.")
    if a["rr"] >= 22:
        notes.append("**Tachypnea:** check SpO₂ and arterial blood gas (hypoxaemia, metabolic acidosis). "
                     "Get a chest X-ray to look for pneumonia or ARDS.")
    if a["wbc"] < 4000:
        notes.append("**Leukopenia:** request a differential count. If neutrophils are <0.5 × 10⁹/L, treat as "
                     "neutropenic sepsis with an anti-pseudomonal beta-lactam within 1 hour.")
    elif a["wbc"] > 20000:
        notes.append("**Marked leukocytosis:** check differential and blood film. Also consider non-infectious "
                     "causes (corticosteroids, haematological disease).")
    if a["altered"]:
        notes.append("**Altered mentation:** check capillary blood glucose now and assess GCS. Protect the airway "
                     "if GCS ≤ 8. Consider CNS infection (meningitis/encephalitis).")
    if a["hyperlactatemia"]:
        notes.append("**Raised lactate:** repeat within 2–4 hours. Use serial lactate to guide resuscitation, "
                     "with individualized fluid decisions rather than giving fluid until lactate normalizes.")
    return notes


def build_treatment_plan(a):
    """Return (summary, [(section_title, [bullets])]) for the current assessment."""
    tier = a["tier"]
    sections = []

    if tier == "Low":
        summary = (f"Sepsis risk index {a['risk']}%. SIRS {len(a['sirs'])}/4, qSOFA {len(a['qsofa'])}/3. "
                   "No sepsis criteria met; sepsis is unlikely on current data.")
        sections.append(("Antimicrobials", [
            "Do not start empirical broad-spectrum antibiotics. When infection is unlikely and there is no shock, "
            "SSC 2026 suggests deferring antimicrobials and monitoring closely.",
            "If a localized infection is clinically obvious (e.g. uncomplicated UTI, cellulitis), treat it with "
            "targeted therapy according to local guidelines.",
        ]))
        sections.append(("Monitoring", [
            "Continue routine observations and re-screen with SIRS / NEWS2 if any parameter changes.",
            "Escalate if: temperature >38°C or <36°C, HR >90, RR ≥22, SBP ≤100 mmHg, new confusion, or lactate >2 mmol/L.",
        ]))

    elif tier == "Moderate":
        summary = (f"Sepsis risk index {a['risk']}%. SIRS {len(a['sirs'])}/4, qSOFA {len(a['qsofa'])}/3. "
                   "Possible sepsis without shock: needs a rapid, time-limited assessment.")
        sections.append(("Rapid clinical assessment (time-limited)", [
            "Look for an infection source: chest, urine, abdomen, skin/soft tissue, lines/devices, CNS.",
            "Consider non-infectious mimics: pulmonary embolism, pancreatitis, myocardial infarction, drug reaction, "
            "adrenal crisis, dehydration.",
            "Sepsis is a clinical diagnosis; do not rule it in or out with a single biomarker.",
        ]))
        sections.append(("Investigations", [
            "Blood cultures (2 sets) as soon as possible, ideally before antimicrobials.",
            "Serum lactate; CBC with differential; creatinine, bilirubin, platelets, INR (organ-dysfunction screen); "
            "blood glucose; urinalysis and urine culture.",
            "Imaging guided by the suspected source (e.g. chest X-ray, ultrasound).",
            "Do not use procalcitonin to decide whether to start antibiotics; use clinical evaluation.",
        ]))
        sections.append(("Antimicrobials", [
            "If concern for infection persists after rapid assessment, give antimicrobials within 3 hours of when "
            "sepsis was first suspected.",
            "If infection becomes probable or the patient deteriorates, give them immediately (ideally within 1 hour).",
            "Choose the empirical agent by suspected source and local antibiogram. Add MDR/MRSA coverage only for "
            "patients at high risk. No empirical antifungals.",
        ]))
        sections.append(("Fluids & monitoring", [
            "A routine 30 mL/kg bolus is not indicated without hypoperfusion. Correct dehydration with a balanced "
            "crystalloid and reassess.",
            "Observations at least hourly, with urine output. Repeat lactate within 2–4 h if it was >2 mmol/L.",
            "Escalate to the high-risk pathway if SBP <90 mmHg, lactate rises above 2 mmol/L, new confusion, "
            "or qSOFA ≥2.",
        ]))

    else:  # High
        shock = a["shock"]
        summary = (f"Sepsis risk index {a['risk']}%. SIRS {len(a['sirs'])}/4, qSOFA {len(a['qsofa'])}/3. "
                   f"{a['phenotype']}. This is a medical emergency; treatment and resuscitation start immediately.")
        sections.append(("Immediate actions (Hour-1)", [
            "Senior clinician review now; activate the sepsis huddle / code sepsis protocol if available.",
            "Secure IV access. Give oxygen titrated to SpO₂ 94–98% (88–92% if at risk of CO₂ retention).",
            "Blood cultures before antimicrobials, without delaying them. Measure lactate and repeat it serially.",
        ]))
        sections.append(("Antimicrobials", [
            "IV broad-spectrum antimicrobials immediately, ideally within 1 hour of recognition.",
            "Choose by suspected source and local antibiogram. Add MDR/MRSA coverage only if risk factors are present "
            "(recent hospitalization, prior colonization, recent broad-spectrum antibiotics).",
            "For beta-lactams, give a loading dose followed by prolonged infusion. Adjust doses to renal function.",
            "No routine empirical antifungals; consider them only for patients at high fungal risk.",
        ]))
        if shock or a["hypotension"] or a["severe_hypoperfusion"]:
            fluids = [
                "Give at least 30 mL/kg IV crystalloid within the first 3 hours. Individualize the volume; use "
                "ideal/adjusted body weight if BMI >30.",
                "Prefer balanced crystalloids (Ringer's lactate / Plasma-Lyte) over 0.9% saline (use saline if traumatic "
                "brain injury). No starches or gelatin.",
                "Guide further fluid with dynamic measures (passive leg raise, pulse pressure variation) and "
                "capillary refill time.",
            ]
        else:
            fluids = [
                "No hypotension or severe hypoperfusion right now: give fluid guided by perfusion (capillary refill "
                "time, dynamic measures) rather than a fixed volume.",
                "Prefer balanced crystalloids. No starches or gelatin.",
                "If SBP falls below 90 mmHg or lactate reaches ≥4 mmol/L, give at least 30 mL/kg crystalloid within 3 hours.",
            ]
        sections.append(("Fluid resuscitation", fluids))
        if shock or a["hypotension"]:
            sections.append(("Vasopressors & haemodynamics", [
                "If hypotension persists during or after the initial fluid, start norepinephrine (first-line). In "
                "unstable shock, fluids and vasopressor can run together.",
                "Start it peripherally rather than waiting for central access. Target MAP 65 mmHg "
                "(60–65 mmHg if age ≥65).",
                "If norepinephrine requirement is escalating, add vasopressin. If MAP is still inadequate, add epinephrine.",
                "If there is cardiac dysfunction with persistent hypoperfusion, add dobutamine (or use epinephrine alone).",
                "Septic shock: IV corticosteroids are suggested (commonly hydrocortisone 200 mg/day in divided doses) "
                "while vasopressor need continues.",
                "Insert an arterial line when feasible.",
            ]))
        else:
            sections.append(("Haemodynamic watch", [
                "Monitor BP closely. If SBP <90 mmHg (MAP <65) persists after fluids, start norepinephrine with a "
                "target MAP of 65 mmHg.",
            ]))
        sections.append(("Source control & disposition", [
            "Find the source with targeted imaging. If source control is needed (drainage, debridement, device "
            "removal), do it early, ideally within 6 hours of diagnosis. Source-control simulation: Tab 3.",
            "ICU review. If the patient needs ICU care, admit within 6 hours.",
            "Urinary catheter for hourly urine output (aim ≥0.5 mL/kg/h); repeat organ-function labs.",
            "Later: de-escalate antibiotics when culture results are available; prefer shorter courses once source "
            "control is adequate.",
        ]))

    notes = finding_specific_notes(a)
    if notes:
        sections.append(("Findings-specific considerations", notes))
    return summary, sections



# CLINICAL ASSISTANT (rule-based, guideline knowledge base)

def assistant_reply(prompt, a):
    p = prompt.lower()
    tier = a["tier"]
    ctx = f"*Current patient: {a['risk']}% sepsis risk index, {tier} risk ({a['phenotype']}).*"

    def has(pattern):
        return re.search(pattern, p) is not None

    answers = []

    if has(r"\b(hi|hello|hey)\b") and len(p.split()) <= 3:
        answers.append("Hello. I can answer questions about this patient's status, antibiotics, fluids, "
                       "vasopressors, steroids, lactate, investigations, source control, oxygen and ICU admission.")

    if has(r"\b(status|stable|safe|condition|how is|risk|prognos)"):
        if tier == "Low":
            answers.append("The patient is currently stable: no SIRS criteria and no organ-dysfunction signs. "
                           "Continue routine observations and re-screen if anything changes.")
        elif tier == "Moderate":
            found = "; ".join(s.replace("⚠️ ", "") for s in a["sirs"]) or "early warning signs"
            answers.append(f"The patient is not yet stable. Findings: {found}. This is possible sepsis without shock: "
                           "complete a rapid assessment, send cultures and lactate, and monitor at least hourly.")
        else:
            answers.append(f"The patient is critical: {a['phenotype'].lower()}. qSOFA {len(a['qsofa'])}/3, "
                           f"lactate {a['lactate']} mmol/L, SBP {a['sbp']} mmHg. Start the Hour-1 sepsis bundle "
                           "now and get a senior/ICU review.")

    if has(r"(antibiot|antimicrob|medicine|medication|drug|meropenem|piperacillin|ceftriaxone|vancomycin)"):
        if tier == "Low":
            answers.append("**Antibiotics:** not indicated now. When infection is unlikely and there is no shock, "
                           "SSC 2026 suggests deferring antimicrobials and monitoring closely. Treat any obvious "
                           "local infection with targeted therapy.")
        elif tier == "Moderate":
            answers.append("**Antibiotics:** take blood cultures first. If concern for infection persists after a "
                           "rapid assessment, give antimicrobials within 3 hours of first suspicion (immediately if "
                           "infection becomes probable). Choose by suspected source and local antibiogram. No "
                           "routine MDR or antifungal cover.")
        else:
            answers.append("**Antibiotics:** IV broad-spectrum antimicrobials immediately, ideally within 1 hour. "
                           "Take blood cultures first, without delaying treatment. Choose by source and local "
                           "antibiogram. Common choices are piperacillin-tazobactam or a third-generation "
                           "cephalosporin; use a carbapenem (e.g. meropenem) only if ESBL/MDR risk is high; add "
                           "vancomycin only for MRSA risk. For beta-lactams, give a loading dose then prolonged "
                           "infusion. Adjust doses to renal function and de-escalate once cultures return.")

    if has(r"(fluid|saline|crystalloid|bolus|ringer|plasma-?lyte|albumin)"):
        if a["shock"] or a["hypotension"] or a["severe_hypoperfusion"]:
            answers.append("**Fluids:** this patient has hypotension/hypoperfusion. Give at least 30 mL/kg IV balanced "
                           "crystalloid within 3 hours, then reassess with dynamic measures (passive leg raise) and "
                           "capillary refill. Avoid starches and gelatin. Albumin is only for patients who need "
                           "large crystalloid volumes.")
        else:
            answers.append("**Fluids:** no hypotension or severe hypoperfusion, so a fixed 30 mL/kg bolus is not "
                           "indicated. Correct dehydration with a balanced crystalloid and reassess perfusion.")

    if has(r"(vasopress|norepinephrine|noradrenaline|vasopressin|epinephrine|adrenaline|\bbp\b|blood pressure|\bmap\b|hypotens)"):
        if a["hypotension"]:
            answers.append("**Vasopressors:** if SBP stays <90 mmHg after initial fluid, start norepinephrine "
                           "(first-line), peripherally if needed. Target MAP 65 mmHg (60–65 if age ≥65). Add "
                           "vasopressin if the dose is escalating, then epinephrine if MAP is still inadequate.")
        else:
            answers.append(f"**Vasopressors:** not needed now (SBP {a['sbp']} mmHg). They are indicated only if "
                           "hypotension persists after fluid resuscitation; norepinephrine is first-line, target MAP 65 mmHg.")

    if has(r"(steroid|hydrocortisone|corticosteroid)"):
        if a["shock"]:
            answers.append("**Corticosteroids:** in septic shock, SSC suggests IV corticosteroids (commonly "
                           "hydrocortisone 200 mg/day in divided doses) while the vasopressor requirement continues.")
        else:
            answers.append("**Corticosteroids:** not indicated without septic shock (persistent vasopressor need).")

    if has(r"(lactate|lactic)"):
        answers.append(f"**Lactate:** current value is {a['lactate']} mmol/L. >2 mmol/L indicates hypoperfusion: repeat "
                       "within 2–4 h. ≥4 mmol/L calls for at least 30 mL/kg crystalloid. Use serial values to guide "
                       "resuscitation, not as a target to chase with fluids.")

    if has(r"(culture|test|investigat|\blab|procalcitonin|\bpct\b|x-?ray|imaging)"):
        answers.append("**Investigations:** blood cultures ×2 before antibiotics; lactate; CBC with differential; "
                       "creatinine, bilirubin, platelets, INR; glucose; urinalysis/urine culture; source-guided "
                       "imaging. Procalcitonin should not decide whether to start antibiotics; it can help "
                       "decide when to stop them.")

    if has(r"(surg|source control|\bbci\b|robot|operat|drain|abscess)"):
        if tier == "High":
            answers.append("**Source control:** identify the source with imaging. If drainage, debridement or "
                           "device removal is needed, do it early, ideally within 6 hours of diagnosis. The "
                           "digital-twin simulation is available in Tab 3.")
        else:
            answers.append("**Source control:** there is no indication for an intervention at this risk level. "
                           "Surgery is only for a confirmed drainable or removable source. Tab 3 unlocks for "
                           "high-risk patients.")

    if has(r"(fever|temperature|paracetamol|acetaminophen|antipyretic)"):
        answers.append(f"**Temperature:** current {a['temp']}°C. Paracetamol for comfort if febrile; actively cool "
                       "if ≥40°C. Hypothermia (<36°C) needs active warming and predicts worse outcomes.")

    if has(r"(oxygen|spo2|saturation|breath|ventilat)"):
        answers.append("**Oxygen:** titrate to SpO₂ 94–98% (88–92% if at risk of CO₂ retention). Check an arterial "
                       f"blood gas if RR ≥22 (current RR {a['rr']}).")

    if has(r"(\bicu\b|intensive care|admit)"):
        answers.append("**ICU:** if the patient needs ICU care (vasopressors, respiratory failure, persistent "
                       "hypoperfusion), admit within 6 hours." if tier == "High"
                       else "**ICU:** not currently indicated. Reassess if the patient moves to high risk.")

    if has(r"(antifungal|fungal|candida)"):
        answers.append("**Antifungals:** not recommended empirically; only case-by-case for very high fungal risk.")

    if has(r"(sirs|qsofa|criteria|definition|what is sepsis)"):
        answers.append("**Definitions:** SIRS = 2 or more of temperature >38/<36°C, HR >90, RR >20, WBC >12k/<4k. "
                       "qSOFA = RR ≥22, altered mentation, SBP ≤100 (≥2 means higher risk of poor outcome). "
                       "Sepsis-3: life-threatening organ dysfunction caused by a dysregulated response to infection. "
                       "SSC 2026 recommends SIRS/NEWS over qSOFA as a single screening tool.")

    if has(r"(plan|treat|manage|what should|next step)") and not answers:
        summary, sections = build_treatment_plan(a)
        lines = [summary] + [f"- **{title}:** {bullets[0]}" for title, bullets in sections]
        answers.append("\n".join(lines) + "\n\nSee Tab 2 for the full plan.")

    if not answers:
        answers.append("I could not match that question. You can ask about patient status, antibiotics, fluids, "
                       "vasopressors, steroids, lactate, investigations, source control, oxygen or ICU admission.")

    return "\n\n".join(answers) + f"\n\n{ctx}\n\n<sub>{GUIDELINE_NOTE}</sub>"


# --- SIDEBAR (ADMIN PANEL) ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2083/2083213.png", width=80)
    st.markdown("<h2 style='color:#00e6ff;'>SYSTEM OVERRIDE</h2>", unsafe_allow_html=True)
    st.markdown("---")
    if st.button("🔴 EMERGENCY SYSTEM RESET"):
        st.session_state.clear()
        st.rerun()

st.markdown("<div class='title-glow'>⚙️ PROJECT AUTOMED NEXUS</div>", unsafe_allow_html=True)
st.write("**Complete Autonomous Ecosystem: ML (Sepsis) + GenAI (Doctor) + BCI (Surgeon)**")

# --- INITIALIZE SESSION STATE ---
for _key, _value in DEFAULTS.items():
    st.session_state.setdefault(_key, _value)
st.session_state.setdefault("chat_history", [])

# --- 4 TABS LAYOUT ---
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 1. Sepsis ML Predictor",
    "🧠 2. GenAI Doctor Suggestion",
    "🤖 3. 3D BCI Surgeon",
    "💬 4. Live AI Consultation"
])


# TAB 1: SIRS & qSOFA ENGINE + RISK INDEX

with tab1:
    st.subheader("Clinical Telemetry & Formal SIRS Checklist Engine")
    st.write("Evaluating systemic inflammation using standard 4-parameter SIRS and qSOFA criteria.")

    # --- Prescription / lab report upload -> auto-fill parameters ---
    uploaded = st.file_uploader(
        "📄 Upload prescription / lab report to auto-fill the parameters (PDF, JPG, PNG or TXT)",
        type=["pdf", "png", "jpg", "jpeg", "txt"],
    )
    if uploaded is not None:
        signature = f"{uploaded.name}-{uploaded.size}"
        if st.session_state.get("upload_sig") != signature:
            text, error = extract_text(uploaded)
            found = parse_report(text) if text else {}
            st.session_state["upload_result"] = {
                "error": error,
                "rows": apply_values(found),
                "missing": [LABELS[k] for k in LABELS if k not in found],
            }
            st.session_state["upload_sig"] = signature
        result = st.session_state.get("upload_result", {})
        if result.get("error"):
            st.error(result["error"])
        elif result.get("rows"):
            st.success(f"Auto-filled {len(result['rows'])} parameter(s) from **{uploaded.name}**. "
                       "Verify them against the original report.")
            st.table(pd.DataFrame(result["rows"]))
            if result["missing"]:
                st.caption("Not found in the report (current values kept): " + ", ".join(result["missing"]))
        else:
            st.warning("No recognizable vital signs or lab values were found in this file.")

    col1, col2 = st.columns([1, 1.5])

    with col1:
        st.write("**Patient Vitals & Lab Inputs:**")
        hr = st.slider("Heart Rate (bpm)", 30, 200, key="hr", help="Normal: 60-100")
        bp = st.slider("Systolic BP (mmHg)", 50, 220, key="sbp", help="Normal: 90-120")
        temp = st.slider("Temperature (°C)", 32.0, 43.0, step=0.1, key="temp", help="Normal: 36.5-37.5")
        resp_rate = st.slider("Respiratory Rate (breaths/min)", 6, 50, key="rr", help="Normal: 12-20")
        wbc = st.slider("WBC Count (cells/µL)", 500, 40000, step=100, key="wbc", help="Normal: 4,000 - 12,000")
        lactate = st.slider("Serum Lactate (mmol/L)", 0.5, 15.0, step=0.1, key="lactate",
                            help="Normal: < 2.0. >2 = hypoperfusion, ≥4 = severe hypoperfusion")
        altered = st.checkbox("Altered mental status (GCS < 15 / new confusion)", key="altered")

        assessment = assess_patient(hr, bp, temp, resp_rate, wbc, lactate, altered)
        risk_score = assessment["risk"]
        st.session_state["assessment"] = assessment
        st.session_state["risk_percent"] = risk_score
        st.session_state["sepsis_risk"] = f"{assessment['tier']} Risk"

    with col2:
        st.write("**Live SIRS & Organ Failure Diagnostic Panel:**")

        sirs_count = len(assessment["sirs"])
        st.markdown(f"### SIRS Criteria Met: **{sirs_count} / 4**")
        if sirs_count >= 2:
            st.error("🔴 **SIRS Positive Status:** Confirmed (≥ 2 parameters met). Systemic inflammation detected.")
        else:
            st.success(f"🟢 **SIRS Negative Status:** Only {sirs_count}/4 criteria met.")

        with st.expander("📋 View Detailed SIRS Checklist Breakdown", expanded=True):
            if assessment["sirs"]:
                for item in assessment["sirs"]:
                    st.write(item)
            else:
                st.write("All SIRS parameters within healthy baseline ranges.")

        qsofa_items = assessment["qsofa"]
        st.markdown(f"**qSOFA Organ Dysfunction Score:** `{len(qsofa_items)}/3`"
                    + (f" ({', '.join(qsofa_items)})" if qsofa_items else ""))
        st.markdown(f"**Lactate:** `{lactate} mmol/L`"
                    + (" (severe hypoperfusion)" if assessment["severe_hypoperfusion"]
                       else " (hypoperfusion)" if assessment["hyperlactatemia"] else " (normal)"))

    # Final Status Banner
    st.markdown("---")
    tier = assessment["tier"]
    status_text = f"CLINICAL STATUS: {tier.upper()} RISK ({assessment['phenotype'].upper()}) ({risk_score}%)"
    if tier == "High":
        st.markdown(f"<div class='risk-high'>🚨 {status_text}</div>", unsafe_allow_html=True)
        st.markdown("<div class='alert-red'>⚠️ CRITICAL ALERT: Organ dysfunction / hypoperfusion criteria met. "
                    "Start the sepsis Hour-1 bundle (Tab 2). Source-control module unlocked (Tab 3).</div>",
                    unsafe_allow_html=True)
    elif tier == "Moderate":
        st.markdown(f"<div class='risk-moderate'>⚠️ {status_text}</div>", unsafe_allow_html=True)
        st.markdown("<div class='alert-amber'>WARNING: Sepsis screening is positive. Complete a rapid sepsis "
                    "assessment, cultures and lactate (Tab 2).</div>", unsafe_allow_html=True)
    else:
        st.markdown(f"<div class='risk-low'>✅ {status_text}</div>", unsafe_allow_html=True)
        st.markdown("<div class='alert-green'>Patient vitals and cellular markers within safe clinical baseline. "
                    "Continue routine monitoring.</div>", unsafe_allow_html=True)
    st.caption("Sepsis Risk Index: a rule-based severity score (1–100) built from SIRS, qSOFA, lactate and the degree "
               "of each abnormality. Tier bands: Low 1–29, Moderate 30–69, High 70–99. It is not a validated "
               "probability of sepsis.")


# TAB 2: GEN AI DOCTOR SUGGESTION

with tab2:
    st.subheader("Clinical Decision Board (Guideline-Based Treatment Plan)")
    a = st.session_state["assessment"]

    if a["tier"] == "High":
        st.error(f"⚠️ Patient is critical with {a['risk']}% Sepsis Risk ({a['phenotype']}).")
    elif a["tier"] == "Moderate":
        st.warning(f"⚠️ Patient needs rapid sepsis assessment: {a['risk']}% Sepsis Risk ({a['phenotype']}).")
    else:
        st.success(f"✅ Patient is stable. Sepsis Risk: {a['risk']}%. Routine monitoring.")

    if st.button("⚡ Generate Treatment Plan"):
        with st.spinner("Applying Surviving Sepsis Campaign 2026 guidance to current vitals..."):
            time.sleep(1.0)
        summary, sections = build_treatment_plan(a)
        st.success("✅ Treatment Plan Generated")
        st.info(f"**🩺 Clinical Summary:** {summary}")
        for i, (title, bullets) in enumerate(sections, start=1):
            st.markdown(f"**{i}. {title}**\n" + "\n".join(f"- {b}" for b in bullets))
        st.caption(GUIDELINE_NOTE)


# TAB 3: 3D BCI SURGEON

with tab3:
    st.subheader("BCI-Trained Autonomous Surgery (Imitation Learning)")
    st.write("Translating expert surgeon EEG patterns into autonomous robotic kinematics.")

    if st.session_state['sepsis_risk'] == "High Risk":
        col_brain, col_term = st.columns([1.5, 1])

        with col_brain:
            st.write("🧠 **3D Surgeon Brain Mapping**")
            z_data = np.random.rand(20, 20) * 10
            fig3d = go.Figure(data=[go.Surface(z=z_data, colorscale='Viridis')])
            fig3d.update_layout(height=400, margin=dict(l=0, r=0, b=0, t=0), paper_bgcolor="rgba(0,0,0,0)")
            brain_placeholder = st.empty()
            brain_placeholder.plotly_chart(fig3d)

        with col_term:
            st.write("🤖 **Neural-to-Motor Terminal**")
            terminal = st.empty()

        if st.button("🔪 Execute Surgery (Digital Twin Simulator)"):
            logs = ""
            for i in range(1, 15):
                new_z = np.random.rand(20, 20) * (i * 2.5)
                fig3d = go.Figure(data=[go.Surface(z=new_z, colorscale='Plasma' if i > 7 else 'Viridis')])
                fig3d.update_layout(height=400, margin=dict(l=0, r=0, b=0, t=0), paper_bgcolor="rgba(0,0,0,0)")
                brain_placeholder.plotly_chart(fig3d)

                logs += f"[{time.strftime('%H:%M:%S')}] Neural Command {i*14} decoded...\n"
                if i == 4: logs += "\n>> ALIGNING ROBOTIC KINEMATICS...\n"
                if i == 8: logs += ">> INITIATING TISSUE INCISION...\n"
                if i == 12: logs += ">> CAUTERIZING & SUTURING...\n\n"

                terminal.markdown(f"<div class='terminal-box'>{logs}</div>", unsafe_allow_html=True)
                time.sleep(0.4)

            st.balloons()
            st.markdown("<h3 style='color:#00ff41;'>✅ Surgery Simulation Completed. Autonomous Source Control Achieved.</h3>", unsafe_allow_html=True)
    else:
        st.write("Surgery module locked. Only available for High-Risk Sepsis patients.")


# TAB 4: LIVE AI CONSULTATION (CHATBOT)

with tab4:
    st.subheader("💬 Ask the GenAI Medical Assistant")
    st.write("Guideline-based clinical assistant (Surviving Sepsis Campaign 2026, Sepsis-3). "
             "Answers use the patient's live data from Tab 1.")

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"], unsafe_allow_html=True)

    if prompt := st.chat_input("Ask about medicines, fluids, surgery, or patient status..."):
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Checking clinical guidelines..."):
                time.sleep(0.6)
                reply = assistant_reply(prompt, st.session_state["assessment"])
            st.markdown(reply, unsafe_allow_html=True)
        st.session_state.chat_history.append({"role": "assistant", "content": reply})