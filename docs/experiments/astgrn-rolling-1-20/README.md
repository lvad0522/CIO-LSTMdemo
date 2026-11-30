# ASTGRN rainfall prediction at 1–20-day rolling leads

This historical replay tests whether archived Central Indian Ocean (CIO) wind information improves daily East Asian rainfall estimates based on local rainfall history. A second comparison measures the contribution of adding rainfall history to a CIO-only model. The completed run covers 2018 and 2019, three random seeds, and every integer lead from 1 to 20 calendar days.

## Experimental design

| Group | Inputs | Comparison |
| --- | --- | --- |
| **Experimental group** | Local historical rainfall and the historical CIO index | Joint-input ASTGRN |
| **Control 1** | Local historical rainfall only | Experimental group vs. Control 1 measures the incremental value of CIO |
| **Control 2** | Historical CIO index only | Experimental group vs. Control 2 measures the incremental value of rainfall history |

All three groups share the ASTGRN architecture, parameter dimensions, paired initializations, training batches and update budget. The input tensor has a value channel and an availability channel for each data source. Each control zeros the two channels of its excluded source. The training climatology and persistence forecasts are reference baselines.

## How the experiment was run

1. **Prepare the input archives.** The rain input and target come from the daily TRMM 3B42 V7 cumulative precipitation product. Bilinear interpolation places the source fields on the 0.25° target grid at 20–40°N and 100–125°E, with 8,181 cells. The focus region covers 23–27°N and 112–121°E, with 629 cells. The CIO series is the wind-only projection of dated CESM 850-hPa zonal wind anomalies onto the archived CIO EOF.
2. **Split chronologically.** Train on 2000–2014, select checkpoints on 2015–2017, and evaluate on 2018–2019. Fit per-cell rainfall input and target min–max scales on the training years. Fit the CIO daily centering and its min–max scale on those same years. Apply the resulting transforms to validation and test data.
3. **Build rolling issues.** Issue forecasts daily at 00:00 UTC. Feed the 14 dated positions from issue day minus 15 to issue day minus 2, with unavailable CIO positions masked. For instance, the 7-day forecast for 20 July 2018 is issued on 13 July and uses input dates from 28 June through 11 July. The model encodes each issue window once and produces 20 lead-specific daily rainfall fields. For every lead, score the same 112 target dates per test year, days 2–29 of each month from June through September.
4. **Train and select paired models.** Run seeds 17, 29 and 43 across 16 spatial tiles, with up to 512 cells per tile. Use 12 epochs, batch size 32, Adam with initial learning rate 0.001, and normalized mean squared error on the target positions. For each tile and seed, jointly select epoch 4, 8 or 12 for all three groups by their mean validation MAE. Keep the chosen weights fixed during the rolling test. Invert target scaling and clip negative rainfall to zero. The laboratory run completed 48 seed–tile jobs across four RTX 3090 GPUs.
5. **Score and compare.** For each year, seed, lead and region, compute MAE, RMSE and signed bias across grid cells and target days in mm per 24 h. Compute temporal Pearson correlation over the 112 days at each cell and average over cells with defined correlation. The CSV records the number of such cells for each group. Persistence uses the last historical daily rain field, and climatology uses the training mean for the target calendar day.

The run verified that the TRMM accumulation periods ended by their issue times. A date-cutoff check perturbed 2019 fields and the portion of 2018 after a selected issue. The fitted scales and that issue's selected inputs were identical. The TRMM files are final retrospective products and the replay assumes access after the observation period ends. Historical release times for the CIO input could not be verified, and the upstream EOF fitting provenance is incomplete. The results describe this archive-based replay.

### Laboratory execution

The laboratory runner uses `prepare.py` to read the original TRMM files and `launch.py` to dispatch training and scoring. With the laboratory runner, its ASTGRN model files, and the dated CIO projection in place, the run procedure is:

```sh
python src/prepare.py --trmm /path/to/TRMM --output data/trmm.npz --workers 6
python src/launch.py --rain data/trmm.npz --wind data/wind_daily.npz --output run \
  --tile-size 512 --batch 32 --epochs 12 --seeds 17 29 43
```

TRMM preparation requires NumPy and h5py. Training uses NumPy, CUDA-enabled PyTorch and the lab runner's four-GPU dispatcher. The [run manifest](run_manifest.json) records the archived runner and input hashes, date checks and job configuration. The Git report includes the aggregate score tables and figure generator. Full training requires access to the laboratory runner and input archives.

## Results

The differences below are experimental group minus control, averaged equally across the 120 year–seed–lead combinations in each region. Lower errors and higher temporal correlation are better.

| Region | Comparison | Δ MAE (mm/24 h) ↓ | Δ RMSE (mm/24 h) ↓ | Δ temporal *r* ↑ |
| --- | --- | ---: | ---: | ---: |
| East Asia | Experimental vs. Control 1 | −0.0300 | +0.0260 | +0.0053 |
| Focus region | Experimental vs. Control 1 | −0.0144 | +0.0393 | +0.0276 |
| East Asia | Experimental vs. Control 2 | −0.0004 | −0.0106 | +0.0051 |
| Focus region | Experimental vs. Control 2 | +0.0553 | +0.0054 | −0.0025 |

Adding CIO to the rainfall-only input reduced average MAE slightly and increased average RMSE in both regions. In the focus region the MAE difference was −0.110 mm/24 h in 2018 and +0.081 mm/24 h in 2019. Adding rainfall to CIO left East Asian MAE almost unchanged and reduced RMSE by about 0.08%. The focus-region averages for the joint-input model were worse than for the CIO-only control on all three metrics. Training climatology had the highest mean temporal correlation in both regions.

The two test years show limited and region-dependent benefit from adding local rain history to CIO. These averages are descriptive. Adjacent leads share target dates, and spatial cells and repeated seeds do not supply independent test years.

## Figures and data

| Figure | Reading guide |
| --- | --- |
| [Seed-averaged scores](mean_scores_by_lead.png) | Each point is the arithmetic mean of three seeds for one lead, year, region and group. |
| [Individual-seed scores](scores_by_lead.png) | Each model–seed curve retains all 20 lead scores. Grey dash–dot lines show training climatology. |
| [Paired differences by seed and year](paired_changes.png) | Each cell compares the experimental group with the named control on the same lead, year and seed. Teal is improvement, orange is deterioration. |

In the heatmap, improvement is experimental minus control for temporal *r* and control minus experimental for MAE and RMSE. Each metric uses a common, zero-centered scale across all of its panels.

[Complete scores](metrics.csv) · [Paired error differences](paired_improvement.csv) · [Figure provenance](figure_manifest.json)

Rebuild the figures from the checked-in tables with NumPy and Matplotlib, from the repository root.

```sh
python docs/experiments/astgrn-rolling-1-20/plot_results.py
```
