# Koshary Team — IDETC26 neuralCAD-Edit Submission

**Team:** Koshary Team  
**Affiliation:** The University of Texas at Austin  
**Harness:** Multi-agent CadQuery v2.6 (`cadquery_agent_v2.py`) via OpenRouter

## Method (short)

Text-only edit requests go through a router, then a planner/coder loop that generates CadQuery code. A geometry gate scores candidates (IoU / official Chamfer, Volume F1, Diff F1) and retries until a valid STEP is produced or budget is exhausted. Known patterns can be handled by deterministic solvers.

## What we ran

| Eval set | Coverage | Notes |
|---|---|---|
| Official 5 qualitative IDs | **4/5 STEP outputs** | Spur gear (`SUJ2G2UMJQR7PMBX_...`) did not produce a valid final edit |
| Stratified 12 holdout | **12/12 valid STEP** | Internal audit; not full 48-request benchmark |

## Scores (official 5 qualitative, custom scorer)

See `scores/hackathon_five_audit.json`. Headline: **beat GPT-5.2 on Diff F1** for rotor blade (0.17 vs 0.11); **Volume F1 win** on hole + grooves (0.98 vs 0.96).

| Request ID | Task | Diff F1 (ours) | Diff F1 (GPT) |
|---|---|---:|---:|
| `3YH2WFSRM22W7DKT_1769773335.525203` | Pin heads | 0.70 | 0.74 |
| `B7A2N74ZJBF9MZHU_1770174133.012106` | Lever prolong | 0.00 | 0.00 |
| `F332D3FXML85WLR2_1769607142.566352` | Rotor blade | **0.17** | 0.11 |
| `ZK22J6VYRKQ2RTFD_1758874422.1403751` | Hole + grooves | 0.00 | 0.00 |

We did **not** run the full official `run_all.ps1` pipeline locally (database + `metric_bar_facets.png` pending). Scores above are from our `score_hackathon_five.py` using the same three metrics.

## Outputs in this folder

```
outputs/
  gpt-5.6-sol-openrouter_cadquery-agent-v2.6_<timestamp>/
    brep_end/<timestamp>/
      tmp.step
      settings.json
```

Four completed qualitative runs are included. STL and 7-view PNG exports were not generated in our local runs; STEP + settings.json are provided per the harness output format.

## Presentation

- `presentation/koshary-team_presentation.pdf` — 3-minute pitch deck
- **Video:** upload separately to the shared Google Drive as `koshary-team.mp4`

## How to run our harness

```powershell
uv sync
# set OPENROUTER_API_KEY, update src/config/edit_192_external.json paths
uv run python src/scripts_benchmark_inference/run_harness.py --config src/config/openrouter_pilot_local.json
```

Harness entry points: `src/harnesses/cadquery_agent_v2.py`, `src/harnesses/cadquery_script_v2.py`, `src/vlms/openrouter.py`.
