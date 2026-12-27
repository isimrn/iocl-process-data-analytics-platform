# Module 6: Dashboard

Integrates all 5 module outputs into a single interactive HTML dashboard.
No server required — open `dashboard.html` directly in any browser.

## Files

```
src/dashboard/
├── dashboard.html    ← open this in Chrome/Firefox
└── README.md
```

## How to run

```bash
# Step 1 — regenerate all module outputs (if not already done)
python run_pipeline.py

# Step 2 — open the dashboard
open src/dashboard/dashboard.html        # macOS
start src/dashboard/dashboard.html       # Windows
xdg-open src/dashboard/dashboard.html   # Linux
```

## Dashboard tabs

| Tab | Module | What it shows |
|-----|--------|---------------|
| 🏠 Summary | All | KPI cards, pipeline findings, top 5 recommendations, full time series |
| 📊 EDA | M2 | Yield/conversion time series, shift comparison, yield category breakdown |
| 🎯 RCA | M3 | Correlation ranking, disturbance Pareto, 6M fishbone (interactive) |
| 🔧 Bottleneck | M4 | CV% ranking (all 21 params), stage analysis, what-if yield gain |
| 📈 SPC | M5 | Control chart with violations, WE rule heatmap, Cpk for all 11 params |
| 🎯 DMAIC | M6 | 5-phase tracker (click each phase), full control plan table |

## Key findings displayed

- **Cpk = 0.574** across all parameters — 78,000 PPM defect rate
- **314 WE violations** — all Rule 3/4 (drift), zero Rule 1/2 (no spikes)
- **Primary root cause**: Control_Stability_Index r=−0.101, p=0.0003
- **System bottleneck**: Control System stage — PID gains CV > 50%
- **Best what-if**: Reduce Energy_Consumption CV 19%→10% = +1.11% yield
