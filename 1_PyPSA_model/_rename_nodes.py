import os

BASE = "f:/13_Research_with_Kats/1_PyPSA_model"

def patch(path, replacements):
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    for old, new in replacements:
        if old in text:
            text = text.replace(old, new)
        else:
            print(f"  WARNING: not found in {os.path.basename(path)}: {repr(old[:70])}")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    print(f"  Patched: {os.path.basename(path)}")

# ── synthetic_data.py ──────────────────────────────────────────────────────
patch(f"{BASE}/synthetic_data.py", [
    ("A (residential) --- B (commercial) --- C (industrial)",
     "Res (residential) --- Com (commercial) --- Ind (industrial)"),
    ("NODES    = [\"A\", \"B\", \"C\"]", "NODES    = [\"Res\", \"Com\", \"Ind\"]"),
    ("Node A (residential)", "Node Res (residential)"),
    ("Node B (commercial)", "Node Com (commercial)"),
    ("Node C (industrial)", "Node Ind (industrial)"),
    ("line_AB (1.5 MW)", "line_ResCom (1.5 MW)"),
    ("\"A\": 2.0 +", "\"Res\": 2.0 +"),
    ("\"B\": 0.8 +", "\"Com\": 0.8 +"),
    ("\"C\": 1.5 *", "\"Ind\": 1.5 *"),
    ("\"A\": np.clip(3 +", "\"Res\": np.clip(3 +"),
    ("\"B\": np.clip(2 +", "\"Com\": np.clip(2 +"),
    ("\"C\": np.clip(1 +", "\"Ind\": np.clip(1 +"),
    ("\"A\": base + 12", "\"Res\": base + 12"),
    ("\"B\": base +  8", "\"Com\": base +  8"),
    ("\"C\": base -  5", "\"Ind\": base -  5"),
    ("Node A (residential, optimal south-facing)", "Node Res (residential, optimal south-facing)"),
    ("Node B (commercial parking canopy, E-bias)", "Node Com (commercial parking canopy, E-bias)"),
    ("Node C (industrial rooftop, W-bias)", "Node Ind (industrial rooftop, W-bias)"),
    ("Node A peak arrivals", "Node Res peak arrivals"),
    ("Node B peak arrivals", "Node Com peak arrivals"),
    ("Node C peak arrivals", "Node Ind peak arrivals"),
    ("\"c_plugs\":    {\"A\": 12, \"B\": 9, \"C\": 6}",
     "\"c_plugs\":    {\"Res\": 12, \"Com\": 9, \"Ind\": 6}"),
])

# ── od_matrix.py ──────────────────────────────────────────────────────────
patch(f"{BASE}/od_matrix.py", [
    ("    A \u2014 Residential   (origin-heavy in AM, destination-heavy in PM)\n    B \u2014 Commercial    (destination-heavy in AM, mixed midday)\n    C \u2014 Industrial    (destination-heavy in AM, some overnight)",
     "    Res \u2014 Residential   (origin-heavy in AM, destination-heavy in PM)\n    Com \u2014 Commercial    (destination-heavy in AM, mixed midday)\n    Ind \u2014 Industrial    (destination-heavy in AM, some overnight)"),
    ("NODES   = [\"A\", \"B\", \"C\"]", "NODES   = [\"Res\", \"Com\", \"Ind\"]"),
    ("# A \u2192 B  (residential \u2192 commercial)", "# Res \u2192 Com  (residential \u2192 commercial)"),
    ("od_flows[(\"A\", \"B\")]", "od_flows[(\"Res\", \"Com\")]"),
    ("# A \u2192 C  (residential \u2192 industrial)", "# Res \u2192 Ind  (residential \u2192 industrial)"),
    ("od_flows[(\"A\", \"C\")]", "od_flows[(\"Res\", \"Ind\")]"),
    ("# B \u2192 A  (commercial \u2192 residential)", "# Com \u2192 Res  (commercial \u2192 residential)"),
    ("od_flows[(\"B\", \"A\")]", "od_flows[(\"Com\", \"Res\")]"),
    ("# B \u2192 C  (commercial \u2192 industrial)", "# Com \u2192 Ind  (commercial \u2192 industrial)"),
    ("od_flows[(\"B\", \"C\")]", "od_flows[(\"Com\", \"Ind\")]"),
    ("# C \u2192 A  (industrial \u2192 residential)", "# Ind \u2192 Res  (industrial \u2192 residential)"),
    ("od_flows[(\"C\", \"A\")]", "od_flows[(\"Ind\", \"Res\")]"),
    ("# C \u2192 B  (industrial \u2192 commercial)", "# Ind \u2192 Com  (industrial \u2192 commercial)"),
    ("od_flows[(\"C\", \"B\")]", "od_flows[(\"Ind\", \"Com\")]"),
    ("    AM peak  (07\u201309)  : A\u2192B (commute to office), A\u2192C (commute to factory)\n    Midday   (11\u201314)  : B\u2192C (business travel), C\u2192B (light return)\n    PM peak  (17\u201319)  : B\u2192A (office home), C\u2192A (factory home)",
     "    AM peak  (07\u201309)  : Res\u2192Com (commute to office), Res\u2192Ind (commute to factory)\n    Midday   (11\u201314)  : Com\u2192Ind (business travel), Ind\u2192Com (light return)\n    PM peak  (17\u201319)  : Com\u2192Res (office home), Ind\u2192Res (factory home)"),
])

# ── ev_coopt_model.py ─────────────────────────────────────────────────────
patch(f"{BASE}/ev_coopt_model.py", [
    ("    A \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500 B\n    \u2502  (A-B)   \u2502\n    \u2502          \u2502  (B-C)\n    \u2502          \u2502\n    \u2514\u2500\u2500(A-C)\u2500\u2500\u2500C",
     "    Res \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500 Com\n    \u2502  (Res-Com)\u2502\n    \u2502           \u2502  (Com-Ind)\n    \u2502           \u2502\n    \u2514\u2500\u2500(Res-Ind)\u2500Ind"),
    ("for bus in [\"A\", \"B\", \"C\"]:\n        n.add(\"Bus\", bus",
     "for bus in [\"Res\", \"Com\", \"Ind\"]:\n        n.add(\"Bus\", bus"),
    ("\"gen_A\": {\"bus\": \"A\"", "\"gen_Res\": {\"bus\": \"Res\""),
    ("\"gen_B\": {\"bus\": \"B\"", "\"gen_Com\": {\"bus\": \"Com\""),
    ("\"gen_C\": {\"bus\": \"C\"", "\"gen_Ind\": {\"bus\": \"Ind\""),
    ("# Node A: residential rooftops", "# Node Res: residential rooftops"),
    ("# Node B: commercial parking canopy", "# Node Com: commercial parking canopy"),
    ("# Node C: industrial/warehouse rooftop", "# Node Ind: industrial/warehouse rooftop"),
    ("(\"solar_A\", \"A\", solar_a_pnom, 12.0)", "(\"solar_Res\", \"Res\", solar_a_pnom, 12.0)"),
    ("(\"solar_B\", \"B\", 0.3,          11.0)", "(\"solar_Com\", \"Com\", 0.3,          11.0)"),
    ("(\"solar_C\", \"C\", 0.5,          13.0)", "(\"solar_Ind\", \"Ind\", 0.5,          13.0)"),
    ("\"line_AB\": {\"bus0\": \"A\", \"bus1\": \"B\"", "\"line_ResCom\": {\"bus0\": \"Res\", \"bus1\": \"Com\""),
    ("\"line_BC\": {\"bus0\": \"B\", \"bus1\": \"C\"", "\"line_ComInd\": {\"bus0\": \"Com\", \"bus1\": \"Ind\""),
    ("\"line_AC\": {\"bus0\": \"A\", \"bus1\": \"C\"", "\"line_ResInd\": {\"bus0\": \"Res\", \"bus1\": \"Ind\""),
    ("for bus in [\"A\", \"B\", \"C\"]:\n        n.add(\"Load\"",
     "for bus in [\"Res\", \"Com\", \"Ind\"]:\n        n.add(\"Load\""),
    ("for bus in [\"A\", \"B\", \"C\"]:\n            x_t = ev_x[bus]",
     "for bus in [\"Res\", \"Com\", \"Ind\"]:\n            x_t = ev_x[bus]"),
    ("    nodes    = [\"A\", \"B\", \"C\"]\n    ev_names = [f\"ev_{b}\" for b in nodes]",
     "    nodes    = [\"Res\", \"Com\", \"Ind\"]\n    ev_names = [f\"ev_{b}\" for b in nodes]"),
])

# ── od_response.py ────────────────────────────────────────────────────────
patch(f"{BASE}/od_response.py", [
    ("f\"{'pi_A':>7}  {'pi_B':>7}  {'pi_C':>7}  \"\n              f\"{'x_A':>5}  {'x_B':>5}  {'x_C':>5}\")",
     "f\"{'pi_Res':>7}  {'pi_Com':>7}  {'pi_Ind':>7}  \"\n              f\"{'x_Res':>5}  {'x_Com':>5}  {'x_Ind':>5}\")"),
    ("pi_A      = float(pi[\"A\"].mean()),\n            pi_B      = float(pi[\"B\"].mean()),\n            pi_C      = float(pi[\"C\"].mean()),\n            ev_x_A    = float(ev_x[\"A\"].mean()),\n            ev_x_B    = float(ev_x[\"B\"].mean()),\n            ev_x_C    = float(ev_x[\"C\"].mean()),",
     "pi_Res    = float(pi[\"Res\"].mean()),\n            pi_Com    = float(pi[\"Com\"].mean()),\n            pi_Ind    = float(pi[\"Ind\"].mean()),\n            ev_x_Res  = float(ev_x[\"Res\"].mean()),\n            ev_x_Com  = float(ev_x[\"Com\"].mean()),\n            ev_x_Ind  = float(ev_x[\"Ind\"].mean()),"),
    ("f\"{pi['A'].mean():>7.3f}  {pi['B'].mean():>7.3f}  \"\n                  f\"{pi['C'].mean():>7.3f}  \"\n                  f\"{ev_x['A'].mean():>5.1f}  {ev_x['B'].mean():>5.1f}  \"\n                  f\"{ev_x['C'].mean():>5.1f}\")",
     "f\"{pi['Res'].mean():>7.3f}  {pi['Com'].mean():>7.3f}  \"\n                  f\"{pi['Ind'].mean():>7.3f}  \"\n                  f\"{ev_x['Res'].mean():>5.1f}  {ev_x['Com'].mean():>5.1f}  \"\n                  f\"{ev_x['Ind'].mean():>5.1f}\")"),
])

# ── main.py ───────────────────────────────────────────────────────────────
patch(f"{BASE}/main.py", [
    ("print(f\"    Nodes     : A (residential), B (commercial), C (industrial)\")",
     "print(f\"    Nodes     : Res (residential), Com (commercial), Ind (industrial)\")"),
    ("print(f\"    EV stock  : A={ev_x['A'].mean():.1f}  B={ev_x['B'].mean():.1f}\"\n          f\"  C={ev_x['C'].mean():.1f}  (daily avg)\")",
     "print(f\"    EV stock  : Res={ev_x['Res'].mean():.1f}  Com={ev_x['Com'].mean():.1f}\"\n          f\"  Ind={ev_x['Ind'].mean():.1f}  (daily avg)\")"),
    ("print(f\"    Arrival rt: A={lam_d['A'].mean():.2f}  B={lam_d['B'].mean():.2f}\"\n          f\"  C={lam_d['C'].mean():.2f}  (daily avg, veh/h)\")",
     "print(f\"    Arrival rt: Res={lam_d['Res'].mean():.2f}  Com={lam_d['Com'].mean():.2f}\"\n          f\"  Ind={lam_d['Ind'].mean():.2f}  (daily avg, veh/h)\")"),
    ("print(f\"    Node A: {pi['A'].mean():+.3f}\")\n    print(f\"    Node B: {pi['B'].mean():+.3f}\")\n    print(f\"    Node C: {pi['C'].mean():+.3f}\")",
     "print(f\"    Node Res: {pi['Res'].mean():+.3f}\")\n    print(f\"    Node Com: {pi['Com'].mean():+.3f}\")\n    print(f\"    Node Ind: {pi['Ind'].mean():+.3f}\")"),
])

# ── main_coupled.py ───────────────────────────────────────────────────────
patch(f"{BASE}/main_coupled.py", [
    ("    nodes = [\"A\", \"B\", \"C\"]\n    pi = pd.DataFrame",
     "    nodes = [\"Res\", \"Com\", \"Ind\"]\n    pi = pd.DataFrame"),
    ("    nodes = [\"A\", \"B\", \"C\"]\n\n    obj0",
     "    nodes = [\"Res\", \"Com\", \"Ind\"]\n\n    obj0"),
    ("'EV stock avg (A/B/C)'", "'EV stock avg (Res/Com/Ind)'"),
    ("'Incentive pi mean (A/B/C)'", "'Incentive pi mean (Res/Com/Ind)'"),
])

# ── scenario_analysis.py ──────────────────────────────────────────────────
patch(f"{BASE}/scenario_analysis.py", [
    ("NODES        = [\"A\", \"B\", \"C\"]", "NODES        = [\"Res\", \"Com\", \"Ind\"]"),
    ("line_overrides={\"line_AB\": {\"s_nom\": 10.0}}",
     "line_overrides={\"line_ResCom\": {\"s_nom\": 10.0}}"),
    ("line_overrides={\"line_AB\": {\"s_nom\": s}}",
     "line_overrides={\"line_ResCom\": {\"s_nom\": s}}"),
])

print("Done. All Python files patched.")
