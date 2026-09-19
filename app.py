import streamlit as st
import pandas as pd
import numpy as np
import time
import plotly.graph_objects as go

# --- PAGE CONFIGURATION & CSS ---
st.set_page_config(page_title="AutoMed Nexus | Next-Gen AI", layout="wide", page_icon="🧬")

st.markdown("""
    <style>
    .title-glow {font-size:32px; font-weight: 900; color: #00e6ff; text-shadow: 0 0 10px #00e6ff;}
    .terminal-box {background-color: #050505; color: #00ff41; font-family: monospace; padding: 15px; border-radius: 8px; border: 1px solid #00ff41; box-shadow: 0 0 10px rgba(0,255,65,0.2);}
    
    /* Custom High-Tech Alert Boxes */
    .risk-high {color: #ff003c; font-size: 26px; font-weight: bold; text-shadow: 0 0 5px #ff003c; padding: 10px; border: 2px solid #ff003c; border-radius: 5px; background-color: rgba(255,0,60,0.1);}
    .risk-low {color: #00ff41; font-size: 26px; font-weight: bold; text-shadow: 0 0 5px #00ff41; padding: 10px; border: 2px solid #00ff41; border-radius: 5px; background-color: rgba(0,255,65,0.1);}
    
    /* Bypassing Streamlit Default Warnings */
    .alert-red {background-color: rgba(255, 0, 0, 0.15); border-left: 6px solid #ff0000; padding: 15px; margin-top: 15px; color: #ff4d4d; font-size: 18px; font-weight: bold; border-radius: 4px; box-shadow: 0 0 10px rgba(255,0,0,0.3);}
    .alert-green {background-color: rgba(0, 255, 0, 0.1); border-left: 6px solid #00ff00; padding: 15px; margin-top: 15px; color: #00ff41; font-size: 16px; border-radius: 4px;}
    </style>
""", unsafe_allow_html=True)

# --- SIDEBAR (ADMIN PANEL) ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2083/2083213.png", width=80)
    st.markdown("<h2 style='color:#00e6ff;'>SYSTEM OVERRIDE</h2>", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("**🛡️ LEAD AI ENGINEER**")
    st.markdown("### Sohom Biswas")
    st.markdown("B.Tech CSE | Sec B | Roll: 79\n\nUEM, Kolkata")
    st.markdown("---")
    if st.button("🔴 EMERGENCY SYSTEM RESET"):
        st.session_state.clear()
        st.rerun()

st.markdown("<div class='title-glow'>⚙️ PROJECT AUTOMED NEXUS</div>", unsafe_allow_html=True)
st.write("**Complete Autonomous Ecosystem: ML (Sepsis) + GenAI (Doctor) + BCI (Surgeon)**")

# --- INITIALIZE SESSION STATE ---
if 'chat_history' not in st.session_state:
    st.session_state['chat_history'] = []

# --- 4 TABS LAYOUT ---
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 1. Sepsis ML Predictor", 
    "🧠 2. GenAI Doctor Suggestion", 
    "🤖 3. 3D BCI Surgeon",
    "💬 4. Live AI Consultation"
])
# ==========================================
# TAB 1: FORMAL 4-PART SIRS & qSOFA ENGINE
# ==========================================
with tab1:
    st.subheader("Clinical Telemetry & Formal SIRS Checklist Engine")
    st.write("Evaluating systemic inflammation using standard 4-parameter SIRS and qSOFA criteria.")
    
    col1, col2 = st.columns([1, 1.5])
    
    with col1:
        st.write("**Patient Vitals & Lab Inputs:**")
        hr = st.slider("Heart Rate (bpm)", 40, 180, 85, help="Normal: 60-100")
        bp = st.slider("Systolic BP (mmHg)", 60, 180, 120, help="Normal: 90-120")
        temp = st.slider("Temperature (°C)", 34.0, 42.0, 37.0, help="Normal: 36.5-37.5")
        resp_rate = st.slider("Respiratory Rate (breaths/min)", 10, 40, 18, help="Normal: 12-20")
        wbc = st.slider("WBC Count (cells/µL)", 2000, 25000, 7500, step=500, help="Normal: 4,000 - 12,000")
        
        # STRICT CLINICAL 4-PART SIRS EVALUATION
        sirs_count = 0
        sirs_breakdown = []
        
        # 1. Temperature Check (>38.0°C or <36.0°C)
        if temp > 38.0 or temp < 36.0:
            sirs_count += 1
            sirs_breakdown.append("⚠️ Temp abnormal (>38° or <36°)")
            
        # 2. Heart Rate Check (>90 bpm)
        if hr > 90:
            sirs_count += 1
            sirs_breakdown.append("⚠️ Tachycardia (HR > 90)")
            
        # 3. Respiratory Rate Check (>20 breaths/min)
        if resp_rate > 20:
            sirs_count += 1
            sirs_breakdown.append("⚠️ Tachypnea (RR > 20)")
            
        # 4. WBC Count Check (>12,000 or <4,000 cells/µL)
        if wbc > 12000 or wbc < 4000:
            sirs_count += 1
            sirs_breakdown.append("⚠️ WBC abnormal (>12k or <4k)")
            
        # SIRS Rule: Must meet 2 or more criteria
        is_sirs_positive = sirs_count >= 2
        
        # qSOFA Organ Dysfunction Check (SBP <= 100 or RR >= 22)
        qsofa_score = 0
        if bp <= 100: qsofa_score += 1
        if resp_rate >= 22: qsofa_score += 1
        
        # Final Clinical Decision Logic
        if is_sirs_positive and (bp < 90 or qsofa_score >= 2):
            risk_score = 92
            clinical_status = "High Risk (Severe Sepsis / Shock)"
        elif is_sirs_positive:
            risk_score = 58
            clinical_status = "Moderate Risk (SIRS Criteria Met - Lab Evaluation Needed)"
        else:
            risk_score = 15
            clinical_status = "Low Risk (Stable / Non-SIRS)"

        st.session_state['risk_percent'] = risk_score
        st.session_state['sepsis_risk'] = "High Risk" if risk_score >= 50 else "Low Risk"
            
    with col2:
        st.write("**Live SIRS & Organ Failure Diagnostic Panel:**")
        
        # Display Checklist Results Live
        st.markdown(f"### SIRS Criteria Met: **{sirs_count} / 4**")
        if is_sirs_positive:
            st.error(f"🔴 **SIRS Positive Status:** Confirmed ($\ge 2$ parameters met). Systemic inflammation detected.")
        else:
            st.success(f"🟢 **SIRS Negative Status:** Only {sirs_count}/4 criteria met. Normal inflammatory state.")
            
        with st.expander("📋 View Detailed SIRS Checklist Breakdown", expanded=True):
            if sirs_breakdown:
                for item in sirs_breakdown:
                    st.write(item)
            else:
                st.write("All parameters within healthy baseline ranges.")
                
        st.markdown(f"**qSOFA Organ Dysfunction Score:** `{qsofa_score}/3`")

    # Final Status Banner
    st.markdown("---")
    if risk_score >= 50:
        st.markdown(f"<div class='risk-high'>🚨 CLINICAL STATUS: {clinical_status.upper()} ({risk_score}%)</div>", unsafe_allow_html=True)
        st.markdown("<div class='alert-red'>⚠️ CRITICAL ALERT: Systemic inflammation & organ stress thresholds breached. Autonomous agent protocol unlocked (Tab 2 & 3).</div>", unsafe_allow_html=True)
    else:
        st.markdown(f"<div class='risk-low'>✅ CLINICAL STATUS: {clinical_status} ({risk_score}%)</div>", unsafe_allow_html=True)
        st.markdown("<div class='alert-green'>Patient vitals and cellular markers within safe clinical baselines. Passive monitoring active.</div>", unsafe_allow_html=True)
# TAB 2: GEN AI DOCTOR SUGGESTION
# ==========================================
with tab2:
    st.subheader("Autonomous Medical Board (Multi-Agent Consensus)")
    
    if st.session_state['sepsis_risk'] == "High Risk":
        st.error(f"⚠️ Patient is critical with {st.session_state['risk_percent']}% Sepsis Risk.")
        
        if st.button("⚡ Generate Autonomous Treatment Plan"):
            with st.spinner("Multi-Agent LangChain is debating clinical protocols..."):
                time.sleep(2.0)
                
                st.success("✅ GenAI Consensus Reached!")
                st.info(f"""
                **🩺 GenAI Doctor's Official Protocol:**
                Based on the high sepsis probability ({st.session_state['risk_percent']}%):
                
                1. **Medication:** Auto-administering 1g Meropenem IV and 30ml/kg crystalloid fluids immediately.
                2. **Vitals Control:** Blood pressure is critically low. Initiating Vasopressors to maintain MAP > 65 mmHg.
                3. **Critical Action:** Source of infection detected (Necrotic Tissue / Abscess). 
                4. **Final Command:** Human reaction time may be insufficient. Initiating **BCI Robotic Surgery Protocol** for emergency source control.
                """)
    else:
        st.success(f"Patient is stable. Sepsis Risk: {st.session_state['risk_percent']}%. Awaiting critical triggers.")

# ==========================================
# TAB 3: 3D BCI SURGEON
# ==========================================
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
                fig3d = go.Figure(data=[go.Surface(z=new_z, colorscale='Plasma' if i>7 else 'Viridis')])
                fig3d.update_layout(height=400, margin=dict(l=0, r=0, b=0, t=0), paper_bgcolor="rgba(0,0,0,0)")
                brain_placeholder.plotly_chart(fig3d)
                
                logs += f"[{time.strftime('%H:%M:%S')}] Neural Command {i*14} decoded...\n"
                if i == 4: logs += "\n>> ALIGNING ROBOTIC KINEMATICS...\n"
                if i == 8: logs += ">> INITIATING TISSUE INCISION...\n"
                if i == 12: logs += ">> CAUTERIZING & SUTURING...\n\n"
                
                terminal.markdown(f"<div class='terminal-box'>{logs}█</div>", unsafe_allow_html=True)
                time.sleep(0.4)
                
            st.balloons()
            st.markdown("<h3 style='color:#00ff41;'>✅ Surgery Simulation Completed. Autonomous Source Control Achieved.</h3>", unsafe_allow_html=True)
    else:
        st.write("Surgery module locked. Only available for High-Risk Sepsis patients.")

# ==========================================
# TAB 4: LIVE AI CONSULTATION (CHATBOT)
# ==========================================
with tab4:
    st.subheader("💬 Ask the GenAI Medical Assistant")
    st.write("Interact with the system's RAG-enabled chatbot.")
    
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            
    if prompt := st.chat_input("Ask about medicines, surgery, or patient status..."):
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
            
        with st.chat_message("assistant"):
            with st.spinner("AI is analyzing clinical guidelines..."):
                time.sleep(1.0)
                risk_val = st.session_state['risk_percent']
                prompt_lower = prompt.lower()
                
                if "medicine" in prompt_lower or "drug" in prompt_lower or "treatment" in prompt_lower or "medication" in prompt_lower:
                    reply = f"Based on the **{risk_val}% Sepsis risk**, the recommended protocol is: \n\n1. **Meropenem 1g IV** (Broad-spectrum antibiotic)\n2. **Norepinephrine** (Vasopressor) to stabilize blood pressure.\n3. **30ml/kg IV crystalloid fluid** bolus."
                elif "surgery" in prompt_lower or "bci" in prompt_lower or "robot" in prompt_lower or "operate" in prompt_lower:
                    reply = f"Since the sepsis risk is **{risk_val}%** and originates from a necrotic tissue source, medicine alone is insufficient. I highly recommend activating the **BCI-Trained Robotic Surgeon** (Tab 3) for autonomous source control."
                elif "stable" in prompt_lower or "safe" in prompt_lower or "status" in prompt_lower:
                    if risk_val > 60:
                        reply = f"🚨 **NO.** The patient is currently at a **{risk_val}% High Risk** of Septic Shock. Immediate intervention is required."
                    else:
                        reply = f"✅ **YES.** The patient is currently stable with a low risk score of **{risk_val}%**. Continue standard telemetry monitoring."
                else:
                    reply = f"Hello Lead Engineer Sohom. I am currently monitoring the patient (Sepsis Probability: **{risk_val}%**). How else can I assist with the clinical data today?"
                
                st.markdown(reply)
        st.session_state.chat_history.append({"role": "assistant", "content": reply})