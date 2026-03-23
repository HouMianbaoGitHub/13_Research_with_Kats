import os

BASE = "f:/13_Research_with_Kats/1_PyPSA_model"

def patch(path, replacements):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    for old, new in replacements:
        count = text.count(old)
        text = text.replace(old, new)
        if count:
            print(f"    [{count}x] {repr(old[:50])} → {repr(new[:50])}")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"  Patched: {os.path.basename(path)}")


# ── generate_paper_figures.py ─────────────────────────────────────────────────
patch(f"{BASE}/generate_paper_figures.py", [
    # NODE_COLORS dict keys
    ('NODE_COLORS  = {"A": "#2271B2", "B": "#D55E00", "C": "#009E73"}',
     'NODE_COLORS  = {"Res": "#2271B2", "Com": "#D55E00", "Ind": "#009E73"}'),
    # c_plugs comment
    ('c_plugs     = params["c_plugs"]          # {"A": 12, "B": 9, "C": 6}',
     'c_plugs     = params["c_plugs"]          # {"Res": 12, "Com": 9, "Ind": 6}'),
    # pos dict in topology figure
    ('    pos = {"A": (0.0, 0.0), "B": (2.0, 0.0), "C": (1.0, 1.73)}',
     '    pos = {"Res": (0.0, 0.0), "Com": (2.0, 0.0), "Ind": (1.0, 1.73)}'),
    # lines_def tuples
    ('        ("A", "B", "1.5 MW\n(N-1 constrained)"),\n        ("B", "C", "2.0 MW"),\n        ("A", "C", "2.0 MW"),',
     '        ("Res", "Com", "1.5 MW\n(N-1 constrained)"),\n        ("Com", "Ind", "2.0 MW"),\n        ("Res", "Ind", "2.0 MW"),'),
    # node_info dict keys
    ('    node_info = {\n        "A": "Residential\n5 MW grid · 4 MW solar\n210 EVs · 12 plugs",\n        "B": "Commercial\n4 MW (130 $/MWh)\n40 EVs · 9 plugs",\n        "C": "Industrial\n3 MW (80 $/MWh)\n50 EVs · 6 plugs",\n    }',
     '    node_info = {\n        "Res": "Residential\n5 MW grid · 4 MW solar\n210 EVs · 12 plugs",\n        "Com": "Commercial\n4 MW (130 $/MWh)\n40 EVs · 9 plugs",\n        "Ind": "Industrial\n3 MW (80 $/MWh)\n50 EVs · 6 plugs",\n    }'),
    # "C" condition in yoff/va for topology node label placement
    ('        yoff = -0.44 if node != "C" else 0.44',
     '        yoff = -0.44 if node != "Ind" else 0.44'),
    ('        va   = "top"  if node != "C" else "bottom"',
     '        va   = "top"  if node != "Ind" else "bottom"'),
    # All for-loop node lists in figure functions
    ('    for node in ["A", "B", "C"]:', '    for node in ["Res", "Com", "Ind"]:'),
    ('    for i, node in enumerate(["A", "B", "C"]):', '    for i, node in enumerate(["Res", "Com", "Ind"]):'),
    # Solar label
    ('            label="Solar PV (Node A)")', 'label="Solar PV (Node Res)")'),
    # LMP spread variable names and labels
    ('    spread_AB = (lmp["B"] - lmp["A"]).clip(lower=0)',
     '    spread_ResCom = (lmp["Com"] - lmp["Res"]).clip(lower=0)'),
    ('    spread_AC = (lmp["C"] - lmp["A"]).clip(lower=0)',
     '    spread_ResInd = (lmp["Ind"] - lmp["Res"]).clip(lower=0)'),
    ('    ax.fill_between(H, 0, spread_AB, alpha=0.60,\n                    color=NODE_COLORS["B"],\n                    label=r"$\lambda_B^{\rm LMP} - \lambda_A^{\rm LMP}$")',
     '    ax.fill_between(H, 0, spread_ResCom, alpha=0.60,\n                    color=NODE_COLORS["Com"],\n                    label=r"$\lambda_{\rm Com}^{\rm LMP} - \lambda_{\rm Res}^{\rm LMP}$")'),
    ('    ax.fill_between(H, 0, spread_AC, alpha=0.60,\n                    color=NODE_COLORS["C"],\n                    label=r"$\lambda_C^{\rm LMP} - \lambda_A^{\rm LMP}$")',
     '    ax.fill_between(H, 0, spread_ResInd, alpha=0.60,\n                    color=NODE_COLORS["Ind"],\n                    label=r"$\lambda_{\rm Ind}^{\rm LMP} - \lambda_{\rm Res}^{\rm LMP}$")'),
    # GEN_COLORS and GEN_LABELS dicts
    ('    GEN_COLORS = {\n        "solar_A": SOLAR_COLOR,\n        "gen_A":   NODE_COLORS["A"],\n        "gen_C":   NODE_COLORS["C"],\n        "gen_B":   NODE_COLORS["B"],\n    }',
     '    GEN_COLORS = {\n        "solar_Res": SOLAR_COLOR,\n        "gen_Res":   NODE_COLORS["Res"],\n        "gen_Ind":   NODE_COLORS["Ind"],\n        "gen_Com":   NODE_COLORS["Com"],\n    }'),
    ('    GEN_LABELS = {\n        "solar_A": r"Solar A (0 \$/MWh)",\n        "gen_A":   r"Grid import A (40 \$/MWh)",\n        "gen_C":   r"CHP C (80 \$/MWh)",\n        "gen_B":   r"Gas peaker B (130 \$/MWh)",\n    }',
     '    GEN_LABELS = {\n        "solar_Res": r"Solar Res (0 \$/MWh)",\n        "gen_Res":   r"Grid import Res (40 \$/MWh)",\n        "gen_Ind":   r"CHP Ind (80 \$/MWh)",\n        "gen_Com":   r"Gas peaker Com (130 \$/MWh)",\n    }'),
    ('    for g in ["solar_A", "gen_A", "gen_C", "gen_B"]:',
     '    for g in ["solar_Res", "gen_Res", "gen_Ind", "gen_Com"]:'),
])


# ── generate_scenario_figures.py ──────────────────────────────────────────────
patch(f"{BASE}/generate_scenario_figures.py", [
    # NODE_COLORS dict keys
    ('NODE_COLORS  = {"A": "#2271B2", "B": "#D55E00", "C": "#009E73"}',
     'NODE_COLORS  = {"Res": "#2271B2", "Com": "#D55E00", "Ind": "#009E73"}'),
    # Line xlabel in sensitivity plot
    ('              xlabel="Line A–B capacity (MW)",',
     '              xlabel="Line Res–Com capacity (MW)",'),
])

print("Done.")
