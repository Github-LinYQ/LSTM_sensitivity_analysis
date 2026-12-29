When relative sensitivity misleads: diagnosing deep-learning dissolved oxygen models during estuarine hypoxia

Supplementary data and analysis code
The CSV files contain aggregate results. The confidential monitoring files, standardized input tensors, individual predictions and model weights are excluded. Earlier public NPZ files cannot reproduce the new analysis.

To redraw the grouped SHAP and station-contrast figures (main-text Figs. 7–10, saved by script index as Fig6–Fig9, plus Fig. S2) from the supplied summaries, run python scripts/plots.py from the unpacked directory. To generate Data S18 and base decomposition panels from Data S4, S5 and S15, run python scripts/decomposition.py. To regenerate main-text Fig. 2 (modeling and gated LSTM workflow), Fig. 4 (bifurcated river-network hydrochemistry and hypoxia hotspots), Fig. 6 (compact test-period skill and hypoxia detection), Fig. 8 (ordered-gradient tiered SHAP shares), and the full four-panel main-text Fig. 11 (including temperature-matched controls in panel d) directly from the supplied summaries, run python scripts/extended_plots.py. Then run python scripts/graphical.py for the graphical abstract. These three plotting commands use Python, NumPy, pandas, Matplotlib, Times New Roman and the supplied aggregate data. Figures are written to the figures directory. Data S1–S19 correspond to the numbered files in results.

Figure layout
Plots use Times New Roman Regular and Bold. Install the fonts locally so that Matplotlib can find them. No font files are distributed. The figure_style.py module sets a width of 160 mm and 10 pt labels. Titles use 11–12 pt. PNG files are 3,200 pixels wide at 508 dpi. Each figure is also saved as a PDF. The original figure rendering environment used Matplotlib 3.5.0. Figure 1 uses the station coordinates in Data S1 and local river layers. The main river channels use data © OpenStreetMap contributors (https://www.openstreetmap.org/copyright). The geospatial layers are not included.
The numbers below the station labels in main-text Fig. 10 (script output Fig9) give the counts of hypoxic events for the pooled record and the test period, in that order. Table S9 in the supplementary document and Data S9 in this archive use different numbering systems. Table S9 summarizes the paired station contrasts from Data S5. Data S9 contains harmonic results.

Reanalysis of the primary results requires authorized access to the nine station files and a CUDA-capable GPU. Use a fresh copy of this archive because processing replaces generated summaries. Put GBK-encoded CSV files named 1.name.csv through 9.name.csv in input. Column order is timestamp (YYYY/M/D-H:MM:SS), WT, pH, DO, EC, Turb, CODMn, AN, TP and TN. Additional columns are ignored. Each station has 30,642 hourly records starting 1 January 2020. The code checks the time grid. Original and revised outputs use different preprocessing.

Run in order
python scripts/prep.py
python scripts/train.py
python scripts/infer.py
python scripts/stats.py
python scripts/extra.py
python scripts/checks.py
python scripts/bounded.py
python scripts/describe.py
python scripts/plots.py
python scripts/decomposition.py
python scripts/graphical.py
python scripts/temperature_match.py

Optional export comparison for S16 and S17
Run python scripts/exports_check.py after inference. This additionally requires xlrd and the restricted earlier station exports, renamed exports/N1.xls through exports/N9.xls. The first sheet contains three header rows followed by time and the same nine fields in the same order. Only unqualified numeric entries at exact hourly times are compared. Neither the hourly files nor these exports are distributed. Matching is a consistency check, not authentication of individual readings.

Tested analysis environment: Python 3.9, PyTorch 2.3.0, CUDA 11.8, NumPy 1.24.3, pandas 2.3.3 and Matplotlib. GPU kernels can vary across systems. Use a clean work directory for new experiments. The supplied parameters are fixed. The seed list is 11, 23, 37, 53 and 71. The script checks saved checkpoint hashes during analysis. The held-out partition never selects a checkpoint. Two historical diagnostic series in S7 and S8 are read as archived inputs by describe.py. These predate screening.

File guide
S1  Channel-specific flags, unique failed hours, accepted hypoxic hours and events, valid days, station coordinates and medians. WT, pH, DO, EC, Turb, CODMn, AN, TP and TN columns are flag counts.
S2  Window counts and target boundaries. N1 and N2 are tabulated only for coverage.
S3  Training settings and per-fit diagnostics. RMSE and MAE use mg/L. R2 and KGE are dimensionless. Dropout is inactive for a single layer. MAD is the mean absolute difference between integrals with eight and sixteen nodes on the verification subset.
S4  Absolute I (mg/L) and share (%) by station, seed, period, subset and predictor. Record pools partitions. Test uses only test hours. All eligible includes hypoxia.
S5  EC contrasts. I values use mg/L, S values use percent, and delta_S, lo, hi and ref_lo/ref_hi use percentage points. abs_lo/abs_hi bound delta_I. Intervals are 95% percentile limits. p and holm compare the share contrast with matched segments. min_candidates counts the least numerous pool of possible starts. See Section S5.
S6  Grouped attributions. Mean absolute values are in mg/L. Slopes and block limits use mg/L per degree Celsius, pH unit or µS/cm. Low, Middle and High refer to predicted ranks. n_hyp counts observed hypoxic targets.
S7  Daily EC regressions by season (r and unstandardized b), WT correlations for all days and the lowest 5%, and archived adjusted correlations.
S8  Earlier median absolute lag attributions in mg/L. Lag 1 is the most recent hour.
S9  Harmonic amplitudes in µS/cm and combined R2.
S10 Test counts, false positives, hit counts, RMSE and hypoxia bias in mg/L.
S11 Secondary restriction using the same fitted networks. strict_delta_S is in percentage points.
S12 Numerical check in percentage points. refined_hyp_delta_S uses the finer integral for all hypoxic windows in both terms. subset_16 and subset_8 use every twentieth window plus all hypoxic windows.
Empty numerical fields indicate an undefined or unreported estimate. N6 has no test hypoxia and N7 has only one test event.

Main-text Fig. 10 (script output Fig9) shows within-fit EC contrasts (Data S5). Pooled and test bars are the medians of five paired contrasts. Test bars are omitted for fewer than five events. N7 has one test event and is tabulated in Table S9. N6 has no test contrast.

Additional checks with the fitted networks held fixed
S13 Physical half-widths of the symmetric uniform offsets. Units are degrees Celsius (WT), pH units, µS/cm (EC anomaly), NTU (Turb), and mg/L (remaining channels). p_out and p_negative are probabilities from 0 to 1, averaged over histories, that at least one shifted EC value lies outside 20–65,000 µS/cm or below zero. Suffix _hyp restricts the average to hypoxic targets. These probabilities describe offsets, not the incidence of sensor faults.
S14 Paired calendar-block sensitivity checks for the original offsets. Each partition begins a fresh grid at its first possible target. hyp_blocks counts blocks with hypoxia. Usable draws contain at least one hypoxic target. Percentile limits require at least five events and five occupied hypoxic blocks. lo_S and hi_S are in percentage points and lo_I and hi_I in mg/L. Fit and resampling seeds are separate.
S15 Same fields and units as S5, recomputed under a window-specific uniform distribution restricted by the EC screen. Offsets outside the admissible interval receive zero density. The remaining interval is renormalized. The other seven responses are unchanged. Matched tests and paired resampling reuse the S5 random streams. This is a separate sensitivity check.
S16 Comparison with earlier exports. on_grid counts export rows at exact hours. numeric counts numeric on-grid entries, numeric_at_4h those at multiples of four hours from midnight, equal those agreeing to an absolute tolerance of 1e-6. linear_match counts additional entries at hours lacking an on-grid numeric value where interpolating between numeric endpoints agrees to the same tolerance. Differences can reflect reporting cadence, coded entries or time alignment. Row counts are repeated by channel.
S17 Original symmetric offsets with and without restriction to DO targets matching earlier exports. verified denotes a time and value match only. Both the reference and the hypoxic subset are restricted. Ensemble hits and false alarms and target counts are repeated by seed. Count them once per station and period. I contrasts use mg/L and S contrasts use percentage points. This restriction was applied separately from S15. Earlier filling of predictors may have used future values, so results are retrospective.
S18 Fit-level decomposition for the pooled record and the test period. Symmetric uses Data S4 and S5. Restricted uses Data S15 for EC only. The columns named EC, other7 and total give mean absolute responses, or sums of responses, for EC, the other seven inputs and all eight inputs. Suffixes _all and _hyp identify the reference and the hypoxic subset. All levels and delta_I differences are in mg/L. The change_*_pct fields are 100 times the ratio of the within-fit difference to the corresponding reference level. delta_S_EC_pp is the paired EC share difference in percentage points. Summing separate one-at-a-time responses does not predict the effect of a joint intervention.
S19 Descriptive comparison using nonhypoxic segments of equal duration, partition and starting month within station. For each target, WT is the mean of its previous 72 temperatures. Segment means must agree within 1 degree Celsius. All qualifying starts receive equal weight for the event. Responses are pooled before normalization. Each event is weighted by duration and overlapping segments are allowed. This analysis uses the original symmetric offsets and requires the restricted processed files produced by prep.py and infer.py. It does not use restricted EC offsets. See Section S8.
S19 events and hours count all eligible hypoxic runs and targets. matched_* and excluded_* indicate coverage. min_starts and median_starts refer to matched events. distinct_control_hours counts the union of candidate target hours. mean_WT_gap_C and mean_abs_WT_gap_C are duration-weighted means of signed and absolute temperature gaps (hypoxia minus each candidate). I and other fields are responses in mg/L, S fields are shares in percent and delta_S_EC is a difference in percentage points. other_pct is the percentage change in the sum of the seven non-EC responses against matched segments. No inference is made from overlapping control segments. The zero coverage row for N6 testing is retained for each seed. Shared counts should be counted only once per station and period.
